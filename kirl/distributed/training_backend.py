"""Training backend hooks used by the Transformers training lifecycle."""

import torch
from transformers import Trainer

from .context import DistributedContext
from .fsdp_backend import FSDPBackend
from .fsdp_config import FSDPConfig
from .ref_policy import create_reference_policy, prepare_reference_policy


class TrainingBackend:
    def validate(self, trainer):
        pass

    def prepare_training(self, trainer, prepare):
        return prepare()

    def create_reference(self, trainer):
        if trainer.is_deepspeed_enabled:
            raise NotImplementedError(
                "Reference policies support single device, DDP and FSDP1/FSDP2; "
                "DeepSpeed is not implemented."
            )
        return create_reference_policy(trainer.model)

    def prepare_reference(self, trainer, reference):
        return prepare_reference_policy(reference, trainer.accelerator)

    def rollout_model(self, trainer):
        wrapped = trainer.model_wrapped
        model = wrapped
        if trainer.is_deepspeed_enabled:
            model = wrapped.module
        elif not trainer.is_fsdp_enabled or trainer.accelerator.state.fsdp_plugin.fsdp_version == 2:
            model = trainer.accelerator.unwrap_model(wrapped, keep_torch_compile=False)
        return model

    def parameters(self, trainer, model):
        if trainer.is_deepspeed_enabled:
            from deepspeed import zero

            for name, parameter in model.named_parameters():
                with zero.GatheredParameters(parameter, enabled=hasattr(parameter, "ds_id")):
                    yield name, parameter.detach()
            return
        if trainer.is_fsdp_enabled:
            version = trainer.accelerator.state.fsdp_plugin.fsdp_version
            if version == 1:
                from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

                # Do not unwrap the FSDP root before gathering its parameters.
                if not FSDP.fsdp_modules(model):
                    raise RuntimeError("Policy must be FSDP1-prepared before weight export.")
                with FSDP.summon_full_params(model, writeback=False, rank0_only=False):
                    # FSDP cleans nested wrapper names inside this context.
                    for name, parameter in model.named_parameters():
                        yield name.replace("_checkpoint_wrapped_module.", ""), parameter.detach()
                return
            if version != 2:
                raise NotImplementedError(f"Unsupported FSDP version: {version}")
            from torch.distributed.tensor import DTensor

            for name, parameter in model.named_parameters():
                tensor = parameter.detach()
                if isinstance(tensor, DTensor):
                    tensor = tensor.full_tensor()
                yield name.replace("_checkpoint_wrapped_module.", ""), tensor
            return

        for name, parameter in model.named_parameters():
            yield name, parameter.detach()


class FSDPTrainingBackend(TrainingBackend):
    def __init__(self, config):
        self.config = config
        self.policy = None

    def validate(self, trainer):
        if not trainer.is_fsdp_enabled or not hasattr(Trainer, "_prepare_for_training"):
            raise ValueError("KiRL FSDP needs the Trainer preparation hook and FSDP enabled")

    def prepare_training(self, trainer, prepare):
        config = self.config
        accelerator = trainer.accelerator
        plugin = accelerator.state.fsdp_plugin
        if plugin.fsdp_version != (2 if config.mode == "FSDP2" else 1):
            raise ValueError("KiRL FSDP mode must match TrainingArguments.fsdp_config['version'].")
        parallelism = getattr(accelerator, "parallelism_config", None)
        if parallelism is not None and parallelism.dp_shard_size != accelerator.num_processes:
            raise ValueError("KiRL FSDP requires a sharding group spanning the training ranks.")
        if plugin.cpu_ram_efficient_loading or getattr(trainer, "is_distributed_loading_by_transformers", False):
            raise ValueError("KiRL FSDP requires a fully loaded policy on each rank before wrapping.")

        activation_checkpointing = plugin.activation_checkpointing
        if self.policy is not trainer.model:
            if trainer.optimizer is not None:
                raise ValueError("KiRL FSDP must prepare the policy before optimizer creation.")
            layer_names = plugin.transformer_cls_names_to_wrap or getattr(trainer.model, "_no_split_modules", None)
            if not layer_names:
                raise ValueError("Set transformer_layer_cls_to_wrap for KiRL FSDP.")
            layer_types = {type(layer) for layer in trainer.model.modules() if type(layer).__name__ in layer_names}
            context = DistributedContext(
                rank=accelerator.process_index,
                local_rank=accelerator.local_process_index,
                world_size=accelerator.num_processes,
                device=accelerator.device,
            )
            backend = FSDPBackend(config, context, trainer._probe)
            trainer.model = trainer.model_wrapped = backend.prepare_mode(
                trainer.model,
                layer_types,
                activation_checkpointing=activation_checkpointing,
                activation_offload=getattr(plugin, "activation_checkpointing_offload", False),
            )
            self.policy = trainer.model

        # The model is already sharded and checkpoint wrappers are installed.
        # Let Trainer register the policy and prepare optimizer/checkpoint state.
        auto_wrap_policy = plugin.auto_wrap_policy
        plugin.auto_wrap_policy = None
        plugin.activation_checkpointing = False
        try:
            prepared = prepare()
        finally:
            plugin.auto_wrap_policy = auto_wrap_policy
            plugin.activation_checkpointing = activation_checkpointing
        self.policy = trainer.model
        return prepared


def training_backend(engine):
    if engine["name"] == "fsdp":
        # Stage 1/4: share develop's explicit preparation before optimizer creation.
        is_v2 = engine.get("fsdp_version", 2) == 2
        fsdp_config = FSDPConfig(
            mode="FSDP2" if is_v2 else "FSDP",
            compute_dtype=getattr(torch, engine["compute_dtype"]),
            param_dtype=getattr(torch, engine["param_dtype"]),
            cpu_offload=engine["cpu_offload"],
            sharding_strategy=None if is_v2 else engine["sharding_strategy"],
            reshard_after_forward=(engine["sharding_strategy"] == "FULL_SHARD") if is_v2 else None,
        )
        return FSDPTrainingBackend(fsdp_config)
    return TrainingBackend()
