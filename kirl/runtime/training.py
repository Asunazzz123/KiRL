"""KiRL's synchronous learner. Accelerate owns device and distributed primitives."""

import json
import math
import time
from contextlib import nullcontext
from dataclasses import asdict
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import torch
from accelerate import Accelerator, DataLoaderConfiguration
from accelerate.utils import DistributedDataParallelKwargs, FullyShardedDataParallelPlugin
from torch.utils.data import DataLoader
from transformers import TrainingArguments, enable_full_determinism, get_scheduler, set_seed
from transformers.trainer_callback import TrainerControl, TrainerState
from transformers.trainer_pt_utils import get_parameter_names
from transformers.trainer_utils import TrainOutput

from ..engine.checkpoint import run_on_main
from .controller import ROUND_ACTIONS, ControllerSnapshot, RLController, RLState


class PolicyPublisher:
    """Keep the gathered parameters alive until all synchronous loads return."""

    def __init__(self, runtime):
        self.runtime = runtime

    def publish(self, *, initial=False):
        runtime = self.runtime
        stage = "weight_sync.initial" if initial else "weight_sync"
        with runtime._probe.stage(stage), runtime._policy_params_for_rollout() as params:
            runtime._generation_backend.update_weight(params)


class TrainingRuntime:
    """Device execution and persistence for RLController, independent of Trainer."""

    def __init__(
        self,
        *,
        model,
        args,
        train_dataset,
        eval_dataset,
        processing_class,
        data_collator,
        optimizer_cls_and_kwargs=None,
        controller_mode="local",
    ):
        if controller_mode not in ("local", "managed"):
            raise ValueError("controller_mode must be local or managed")
        self.controller_mode = controller_mode
        self.controller = self._controller(RLState())
        self.args = args = args or TrainingArguments(output_dir="output")
        if args.deepspeed:
            raise NotImplementedError("KiRL RL supports DDP and FSDP")
        (enable_full_determinism if args.full_determinism else set_seed)(args.seed)
        self.model = self.model_wrapped = model
        self.processing_class = processing_class
        self.train_dataset, self.eval_dataset = train_dataset, eval_dataset
        self.data_collator = data_collator
        self.optimizer_spec = optimizer_cls_and_kwargs
        self.optimizer = self.lr_scheduler = None
        self.callback_handler = SimpleNamespace(callbacks=[])
        self.control = TrainerControl()
        self.state = TrainerState()
        self.publisher = PolicyPublisher(self)
        self.publish_initial = False
        self.resume_contract = None
        plugin = FullyShardedDataParallelPlugin(**args.fsdp_plugin_args) if args.fsdp_plugin_args else None
        if plugin and plugin.activation_checkpointing and args.gradient_checkpointing:
            raise ValueError("Choose either FSDP activation checkpointing or gradient checkpointing")
        handlers = [DistributedDataParallelKwargs(find_unused_parameters=bool(args.ddp_find_unused_parameters))]
        self.accelerator = Accelerator(
            cpu=args.use_cpu,
            mixed_precision="bf16" if args.bf16 else "fp16" if args.fp16 else "no",
            fsdp_plugin=plugin,
            kwargs_handlers=handlers,
            step_scheduler_with_optimizer=False,
            dataloader_config=DataLoaderConfiguration(use_seedable_sampler=True, data_seed=args.data_seed),
        )
        self.is_fsdp_enabled = getattr(self.accelerator.state, "fsdp_plugin", None) is not None
        self.is_deepspeed_enabled = False
        if plugin and not self.is_fsdp_enabled:
            raise ValueError("Requested FSDP but Accelerate did not initialize it")

    def _controller(self, state):
        if self.controller_mode == "managed":
            state.validate_completed()
            return ControllerSnapshot(state)
        return RLController(state)

    def is_world_process_zero(self):
        return self.accelerator.is_main_process

    def add_callback(self, callback):
        self.callback_handler.callbacks.append(callback() if isinstance(callback, type) else callback)

    def event(self, name, **kwargs):
        for callback in self.callback_handler.callbacks:
            hook = getattr(callback, name, None)
            if hook:
                control = hook(
                    self.args,
                    self.state,
                    self.control,
                    model=self.model,
                    optimizer=self.optimizer,
                    lr_scheduler=self.lr_scheduler,
                    processing_class=self.processing_class,
                    **kwargs,
                )
                if control is not None:
                    self.control = control

    def _loader(self, dataset, *, train):
        args = self.args
        loader = DataLoader(
            dataset,
            collate_fn=self.data_collator,
            shuffle=train,
            batch_size=args.per_device_train_batch_size if train else args.per_device_eval_batch_size,
            drop_last=train and args.dataloader_drop_last,
            num_workers=args.dataloader_num_workers,
            pin_memory=args.dataloader_pin_memory,
            generator=torch.Generator().manual_seed(args.seed),
        )
        return self.accelerator.prepare_data_loader(loader)

    def _optimization_roles(self):
        """Parameter sets that share a clipping norm and optimizer group layout."""
        return (self.model.parameters(),)

    def _optimizer(self):
        args = self.args
        decay = set(
            get_parameter_names(
                self.model,
                [torch.nn.LayerNorm],
                [r"bias", r"layernorm", r"rmsnorm", r"(?:^|\.)norm(?:$|\.)", r"_norm(?:$|\.)"],
            )
        )
        decay_params = {p for n, p in self.model.named_parameters() if n in decay}
        groups = []
        for role in self._optimization_roles():
            params = [p for p in role if p.requires_grad]
            for flag in (True, False):
                groups.append(
                    {
                        "params": [p for p in params if (p in decay_params) == flag],
                        "weight_decay": args.weight_decay if flag else 0.0,
                    }
                )
        if self.optimizer_spec:
            cls, kwargs = self.optimizer_spec
            return cls(groups, **kwargs)
        if args.optim == "sgd":
            return torch.optim.SGD(groups, lr=args.learning_rate)
        if args.optim not in ("adamw_torch", "adamw_torch_fused"):
            raise ValueError(f"Unsupported RL optimizer {args.optim}")
        return torch.optim.AdamW(
            groups,
            lr=args.learning_rate,
            betas=(args.adam_beta1, args.adam_beta2),
            eps=args.adam_epsilon,
            fused=args.optim == "adamw_torch_fused",
        )

    def _prepare(self):
        args, acc = self.args, self.accelerator
        if self.is_fsdp_enabled and acc.state.fsdp_plugin.fsdp_version == 2:
            from torch.distributed.tensor import DTensor

            optimizer = self._optimizer()
            # KiRL has already sharded the model. Accelerate remaps parameters by
            # local storage address, which is zero for *both* empty value-head shards.
            empty = {
                p: n for n, p in self.model.named_parameters() if isinstance(p, DTensor) and p.to_local().numel() == 0
            }
            slots = [
                (i, j, empty[p])
                for i, g in enumerate(optimizer.param_groups)
                for j, p in enumerate(g["params"])
                if p in empty
            ]
            self.model_wrapped, self.optimizer = acc.prepare(self.model, optimizer)
            for i, j, name in slots:
                self.optimizer.param_groups[i]["params"][j] = self.model_wrapped.get_parameter(name)
        else:
            self.model_wrapped = acc.prepare_model(self.model)
            if self.is_fsdp_enabled:
                self.model = self.model_wrapped
            self.optimizer = acc.prepare_optimizer(self._optimizer())
        scheduler = get_scheduler(
            args.lr_scheduler_type,
            optimizer=self.optimizer,
            num_warmup_steps=args.get_warmup_steps(self.max_rounds),
            num_training_steps=self.max_rounds,
            scheduler_specific_kwargs=args.lr_scheduler_kwargs,
        )
        self.lr_scheduler = acc.prepare_scheduler(scheduler)

    def train(self, resume_from_checkpoint=None):
        if self.optimizer is not None:
            raise RuntimeError("Create a fresh RL runtime for a new training run")
        args = self.args
        self.loader = self._loader(self.train_dataset, train=True)
        self.accumulation = args.gradient_accumulation_steps
        self.rounds_per_epoch = math.ceil(len(self.loader) / self.accumulation)
        if not self.rounds_per_epoch:
            raise ValueError("Empty training loader")
        self.max_rounds = (
            args.max_steps if args.max_steps > 0 else math.ceil(args.num_train_epochs * self.rounds_per_epoch)
        )
        if args.gradient_checkpointing:
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=args.gradient_checkpointing_kwargs)
        self.training_backend.prepare_training(self, self._prepare)
        if resume_from_checkpoint:
            self._restore(Path(resume_from_checkpoint))
        self.state.max_steps = self.max_rounds
        self.state.global_step = self.controller.state.round_id
        self.state.is_world_process_zero = self.is_world_process_zero()
        self.state.is_local_process_zero = self.accelerator.is_local_main_process
        if self.controller_mode == "managed":
            from .worker import serve_training

            return serve_training(self)
        return self.controller.fit(self)

    def start(self):
        self.started = time.monotonic()
        self.initial_step = self.state.global_step
        self.total_loss = torch.zeros((), device=self.accelerator.device)
        self._bind_rollout_policy()
        if self.publish_initial:
            self.publisher.publish(initial=True)
        self.optimizer.zero_grad()
        self.event("on_train_begin")

    def windows(self):
        cursor = self._cursor(self.state.global_step)
        epoch, skip = cursor["epoch"], cursor["microbatch"]
        while self.state.global_step < self.max_rounds:
            self.loader.set_epoch(epoch)
            self.event("on_epoch_begin")
            iterator = iter(self.loader)
            for _ in range(skip):
                next(iterator)
            while window := list(islice(iterator, self.accumulation)):
                yield window
            epoch, skip = epoch + 1, 0

    def round_context(self, state):
        if not self._probe.enabled or self._probe.iteration_id is not None:
            return nullcontext()
        self._probe.step(state.round_id)
        return self._probe.iteration(state.round_id, policy_version=getattr(self._generation_backend, "version", None))

    def begin_round(self):
        self.model_wrapped.train()
        self.event("on_step_begin")

    def collect(self, window, state):
        return self._collect_experience([(b["prompt"], b["solution"]) for b in window], state)

    def sample_count(self, batch):
        return len(batch.completion_ids) * self.accelerator.num_processes

    def backward(self, batch, count, last):
        model, acc = self.model_wrapped, self.accelerator
        sync = nullcontext() if last else acc.no_sync(model)
        with self._probe.stage("train.microstep"), sync:
            with acc.autocast():
                loss = self.compute_loss(model, {"experience": batch}) / count
            acc.backward(loss)
            return loss.detach()

    def _clip_grad_norm(self, max_norm):
        self.accelerator.clip_grad_norm_(self.model_wrapped.parameters(), max_norm)

    def optimizer_step(self):
        if self.args.max_grad_norm and self.args.max_grad_norm > 0:
            self._clip_grad_norm(self.args.max_grad_norm)
        self.event("on_pre_optimizer_step")
        with self._probe.stage("train.optimizer"):
            self.optimizer.step()
        self.event("on_optimizer_step")
        skipped = self.accelerator.optimizer_step_was_skipped
        if not skipped:
            self.lr_scheduler.step()
        self.optimizer.zero_grad()
        return skipped

    def update_window(self, pending):
        """Execute a complete accumulation window locally, including a short final window."""
        count, loss = len(pending), 0
        while pending:
            batch = pending.popleft()
            last = not pending
            loss += self.backward(batch, count, last)
            del batch
            if not last:
                self.event("on_substep_end")
        return loss, self.optimizer_step()

    def finish_round(self):
        self.state.global_step = self.controller.state.round_id
        self.state.epoch = self.state.global_step / self.rounds_per_epoch
        self.event("on_step_end")

    def account_round(self, loss):
        self.total_loss += loss
        step = self.state.global_step
        epoch_end = step % self.rounds_per_epoch == 0 or step == self.max_rounds
        if epoch_end:
            self.event("on_epoch_end")
        return epoch_end

    def after_round(self, loss):
        epoch_end = self.account_round(loss)
        for action in ROUND_ACTIONS:
            if self.round_requests(epoch_end)[action]:
                self.perform_action(action, loss)

    def round_requests(self, epoch_end):
        args, step = self.args, self.state.global_step

        def due(strategy, interval):
            if strategy == "epoch":
                return epoch_end
            if strategy != "steps":
                return False
            period = math.ceil(interval * self.max_rounds) if interval < 1 else int(interval)
            return step % period == 0

        return {
            "log": self.control.should_log
            or due(args.logging_strategy, args.logging_steps)
            or (args.logging_first_step and step == 1),
            "evaluate": self.control.should_evaluate or due(args.eval_strategy, args.eval_steps),
            "save": self.control.should_save
            or due(args.save_strategy, args.save_steps)
            or (args.save_strategy == "steps" and step == self.max_rounds),
            "stop": self.control.should_training_stop,
        }

    def perform_action(self, action, loss):
        if action == "log":
            self.log(
                {
                    "loss": self.accelerator.reduce(loss, reduction="mean").item(),
                    "learning_rate": self.lr_scheduler.get_last_lr()[0],
                }
            )
            self.control.should_log = False
        elif action == "evaluate":
            self.evaluate()
            self.control.should_evaluate = False
        elif action == "save":
            self._checkpoint()
            self.control.should_save = False
        else:
            raise ValueError(f"Unknown round action {action!r}")

    def log(self, logs):
        self.state.log_history.append(dict(logs, step=self.state.global_step))
        self.event("on_log", logs=logs)

    def end(self):
        step = self.state.global_step
        loss = self.accelerator.reduce(self.total_loss, reduction="mean").item() / max(1, step - self.initial_step)
        metrics = {"train_loss": loss, "train_runtime": time.monotonic() - self.started}
        self.log(metrics)
        self.event("on_train_end")
        return TrainOutput(step, loss, metrics)

    @torch.no_grad()
    def evaluate(self, eval_dataset=None, *, metric_key_prefix="eval"):
        dataset = self.eval_dataset if eval_dataset is None else eval_dataset
        if dataset is None or not len(dataset):
            raise ValueError("Evaluation needs a nonempty dataset")
        model = self.model_wrapped
        was_training = model.training
        self._evaluating = True
        model.eval()
        try:
            losses = []
            for batch in self._loader(dataset, train=False):
                with self.accelerator.autocast():
                    loss, _, _ = self.prediction_step(model, batch, True)
                losses.append(self.accelerator.gather_for_metrics(loss.repeat(len(batch["prompt"]))))
            metrics = {f"{metric_key_prefix}_loss": torch.cat(losses).mean().item()}
            self.log(metrics)
            self.event("on_evaluate", metrics=metrics)
            return metrics
        finally:
            model.train(was_training)
            self._evaluating = False
            self._metrics["eval"].clear()

    def _save(self, output_dir, *, state_dict):
        model = self.accelerator.unwrap_model(self.model_wrapped)
        model.save_pretrained(output_dir, state_dict=state_dict)
        self.processing_class.save_pretrained(output_dir)

    def _cursor(self, step):
        epoch, offset = divmod(step, self.rounds_per_epoch)
        return {
            "epoch": epoch,
            "microbatch": offset * self.accumulation,
            "dataset_size": len(self.train_dataset),
            "world_size": self.accelerator.num_processes,
            "batch_size": self.args.per_device_train_batch_size,
            "accumulation": self.accumulation,
            "drop_last": self.args.dataloader_drop_last,
            "seed": self.args.data_seed,
        }

    def _checkpoint(self):
        path = Path(self.args.output_dir) / f"checkpoint-{self.state.global_step}"
        snapshot = self.controller.checkpoint()
        self.accelerator.save_state(str(path), safe_serialization=False)
        if self.accelerator.num_processes > 1:
            torch.distributed.barrier()

        def write():
            self.state.save_to_json(str(path / "trainer_state.json"))
            (path / "rl_state.json").write_text(json.dumps(asdict(snapshot)), encoding="utf-8")
            (path / "cursor.json").write_text(json.dumps(self._cursor(snapshot.round_id)), encoding="utf-8")
            if self.resume_contract is not None:
                (path / "kirl_resume.json").write_text(json.dumps(self.resume_contract, indent=2), encoding="utf-8")

        run_on_main(self, write)
        self.event("on_save")

    def _restore(self, path):
        state = RLState(**json.loads((path / "rl_state.json").read_text(encoding="utf-8")))
        self.state = TrainerState.load_from_json(str(path / "trainer_state.json"))
        if self.state.global_step != state.round_id:
            raise ValueError("Inconsistent checkpoint round and data cursor")
        if json.loads((path / "cursor.json").read_text(encoding="utf-8")) != self._cursor(state.round_id):
            raise ValueError("Checkpoint data cursor requires the original dataset size and training layout")
        if not all((path / f"random_states_{rank}.pkl").is_file() for rank in range(self.accelerator.num_processes)):
            raise ValueError("Checkpoint is missing rank RNG state")
        self.controller = self._controller(state)
        self.accelerator.load_state(str(path))
