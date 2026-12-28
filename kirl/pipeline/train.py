"""Task-level API for ordered training and accuracy evaluation stages."""

from __future__ import annotations

import gc
import json
import logging
import os
import re
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path
from uuid import uuid4

import torch
from accelerate import PartialState
from omegaconf import OmegaConf
from transformers import TrainerCallback

from ..config import resolve_train_config
from ..config.schema import DatasetSchema
from ..datasets.factory import build_dataset
from ..engine.checkpoint import export_hf_model, run_on_main
from ..profiler import create_probe
from ..utils.determinism import set_deterministic_training
from .artifacts import StagePaths, build_run_report, write_json
from .evaluate import evaluate_accuracy
from .models import load_model
from .profiling import pipeline_adapters
from .train_grpo import GRPOTrainResult, run_grpo_stage, train_grpo
from .train_ppo import PPOTrainResult, run_ppo_stage, train_ppo
from .train_sft import run_sft_stage

__all__ = ["GRPOTrainResult", "PPOTrainResult", "run_task", "train_grpo", "train_ppo"]


@dataclass
class Evaluation:
    every_steps: int | None = None
    batch_size: int = 4
    examples: int = 1319
    generation: dict = field(default_factory=lambda: {"max_new_tokens": 1024, "do_sample": False})

    def __post_init__(self):
        for n in (self.batch_size, self.examples, self.generation.get("max_new_tokens")):
            if type(n) is not int or n <= 0:
                raise ValueError("Specify positive evaluation batch_size, examples and max_new_tokens")
        if self.every_steps is not None and (type(self.every_steps) is not int or self.every_steps < 1):
            raise ValueError("evaluation.every_steps must be a positive integer")


class StageHistory(TrainerCallback):
    def __init__(self, paths, evaluation):
        self.paths = paths
        self.evaluation = evaluation
        self.candidates = {}
        self.step = 0
        self.trainer = None

    def trainer_factory(self, trainer_type, **kwargs):
        self.trainer = trainer_type(**kwargs)
        return self.trainer

    def record(self, step, values):
        with (self.paths.metrics / "history.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({**values, "step": step}) + "\n")

    def on_log(self, args, state, control, logs=None, **kwargs):
        if state.is_world_process_zero and logs:
            self.record(state.global_step, logs)

    def on_step_end(self, args, state, control, **kwargs):
        self.step = state.global_step
        interval = self.evaluation.every_steps if self.evaluation else None
        if interval and self.step % interval == 0 and self.step < state.max_steps:
            self.candidates[self.step] = export_hf_model(self.trainer, self.paths.models / f"step-{self.step}")

    def on_train_end(self, args, state, control, **kwargs):
        self.step = state.global_step


@contextmanager
def _distributed():
    dist = torch.distributed
    owned = int(os.environ.get("WORLD_SIZE", "1")) > 1 and not dist.is_initialized()
    if owned:
        if torch.cuda.is_available():
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
    try:
        yield dist.get_rank() if dist.is_initialized() else 0
    finally:
        if owned:
            dist.destroy_process_group()


def _name(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]*", value):
        raise ValueError(f"Invalid run, stage or task name: {value!r}")
    return value


def _train(kind, config, paths, observer, rank, run_id):
    source = config.resolved["engine"]["model_id"]
    dtype = getattr(torch, config.resolved["engine"]["compute_dtype"])
    if config.resolved["deterministic"]:
        set_deterministic_training(config.resolved["seed"])
    model = load_model(source, dtype)
    runner = {"sft": run_sft_stage, "grpo": run_grpo_stage, "ppo": run_ppo_stage}[kind]
    final = paths.models / "final"
    with create_probe(
        config.profiler,
        run_id=run_id,
        rank=rank,
        algorithm=kind,
        adapters=pipeline_adapters(config.profiler),
    ) as probe:
        try:
            runner(config, model, paths, observer, probe)
        finally:
            observer.trainer = None
    return final


def _execute(kind, raw, paths, evaluation, rank, run_id, base, snapshot):
    observer = StageHistory(paths, evaluation)
    artifacts = {}
    if kind == "evaluate":
        data = OmegaConf.merge(OmegaConf.structured(DatasetSchema), raw.dataset)
        for field_name in ("eval_path", "prompt_template_path"):
            if data[field_name]:
                data[field_name] = str((base / Path(data[field_name]).expanduser()).resolve())
        resolved = {
            "engine": dict(raw.engine),
            "dataset": OmegaConf.to_container(data),
            "evaluation": asdict(evaluation),
        }
        observer.candidates[0] = raw.engine.model_id
    else:
        if kind in ("grpo", "ppo"):
            world = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
            prompts = raw.get("prompts_per_batch", world * raw.get("batch_size", 8))
            if type(prompts) is not int or prompts <= 0 or prompts % world:
                raise ValueError("prompts_per_batch must divide evenly across training ranks")
            if "batch_size" in raw and raw.batch_size != prompts // world:
                raise ValueError("prompts_per_batch must equal batch_size times the training world size")
            raw.batch_size, raw.prompts_per_batch = prompts // world, prompts
        raw.algo = OmegaConf.merge(raw.get("algo", {}), {"name": kind})
        OmegaConf.update(raw, "profiler.global.output_dir", str(paths.profile))
        config = resolve_train_config(raw, base_dir=base, output_dir=paths.checkpoints)
        resolved = dict(config.resolved)
        if evaluation:
            resolved["evaluation"] = asdict(evaluation)
    run_on_main(None, lambda: OmegaConf.save(OmegaConf.create(resolved), snapshot))
    eval_data = build_dataset(resolved["dataset"], split="eval") if evaluation else None
    if evaluation and not eval_data:
        raise ValueError("Supply a nonempty dataset.eval_path for accuracy evaluation")
    if kind != "evaluate":
        final = _train(kind, config, paths, observer, rank, run_id)
        observer.candidates[observer.step] = final
        artifacts["final"] = str(final)
        gc.collect()

    scores = []
    if evaluation:
        dtype = getattr(torch, resolved["engine"].get("compute_dtype", "bfloat16"))
        device = PartialState(cpu=raw.get("training_args", {}).get("use_cpu", False)).device
        for step, model_path in observer.candidates.items():
            score = evaluate_accuracy(
                model_path,
                eval_data,
                dtype=dtype,
                generation=evaluation.generation,
                batch_size=evaluation.batch_size,
                limit=evaluation.examples,
                device=device,
            )
            scores.append({"step": step, "model": str(model_path), **score})
            run_on_main(None, partial(observer.record, step, score))
        best = max(scores, key=lambda item: item["accuracy"])
        artifacts["best"] = best["model"]
        checkpoint = paths.checkpoints / f"checkpoint-{best['step']}"
        if (checkpoint / "trainer_state.json").is_file():
            best["checkpoint"] = str(checkpoint)
    return {
        "artifacts": artifacts,
        "evaluations": scores,
        "global_step": observer.step,
        "best": best if scores else None,
    }


def run_task(task, *, base_dir=None):
    """Run a composed task mapping. Relative inputs and output roots use base_dir."""
    base = Path(base_dir or Path.cwd()).resolve()
    task = OmegaConf.to_container(OmegaConf.create(task), resolve=True, throw_on_missing=True)
    name = _name(task["task"])
    stages = task["stages"]
    if not isinstance(stages, dict) or not stages:
        raise ValueError("task.stages must be a nonempty ordered mapping")

    def check_keys(mapping, allowed, description):
        unknown = set(mapping) - set(allowed)
        if unknown:
            raise ValueError(f"Unknown {description} fields: {sorted(unknown)}")

    check_keys(task, ("task", "stages", "order", "shared", "output"), "task")
    order = task.get("order", list(stages))
    if not isinstance(order, list) or len(order) != len(stages) or set(order) != set(stages):
        raise ValueError("order must list each stage exactly once")
    for stage, spec in stages.items():
        _name(stage)
        check_keys(spec, ("config", "evaluation", "kind"), stage)
        if spec.get("kind", stage) not in ("sft", "grpo", "ppo", "evaluate"):
            raise ValueError(f"Unsupported stage kind for {stage}")
    output = task.get("output", {})
    check_keys(output, ("root", "roots", "run_id"), "output")
    roots = {key: base / Path(value).expanduser() for key, value in output.get("roots", {}).items()}
    if roots.keys() - StagePaths.__dataclass_fields__.keys():
        raise ValueError("Unknown stage output root")
    with _distributed() as rank:
        run_id = run_on_main(None, lambda: _name(output.get("run_id", uuid4().hex)))
        run = base / Path(output.get("root", "outputs")).expanduser() / name / run_id

        def initialize():
            run.mkdir(parents=True, exist_ok=False)
            OmegaConf.save(OmegaConf.create(task), run / "task.yaml")

        run_on_main(None, initialize)
        manifest = {"run_id": run_id, "task": name, "stages": {}}
        for label in order:
            spec = stages[label]
            kind = spec.get("kind", label)
            paths = StagePaths.resolve(run, label, roots)
            entry = manifest["stages"][label] = {
                "kind": kind,
                "status": "running",
                "paths": {k: str(v.relative_to(run) if v.is_relative_to(run) else v) for k, v in asdict(paths).items()},
            }

            def prepare(paths=paths):
                for path in asdict(paths).values():
                    path.mkdir(parents=True, exist_ok=False)
                write_json(run / "manifest.json", manifest)

            try:
                run_on_main(None, prepare)
                raw = OmegaConf.merge(task.get("shared", {}), spec.get("config", {}))
                source = raw.engine.model_id
                if source.startswith("artifact:"):
                    previous, key = source.removeprefix("artifact:").split("/")
                    produced = manifest["stages"].get(previous, {}).get("artifacts", {})
                    if key not in produced:
                        raise ValueError(f"{source} requires a completed earlier stage producing {key!r}")
                    raw.engine.model_id = produced[key]
                elif source.startswith((".", "/", "~")) or (base / source).is_dir():
                    raw.engine.model_id = str((base / Path(source).expanduser()).resolve())
                evaluation = Evaluation(**spec["evaluation"]) if "evaluation" in spec else None
                if kind == "evaluate" and evaluation is None:
                    evaluation = Evaluation()
                logger = logging.getLogger("kirl")
                with ExitStack() as stack:
                    handler = logging.FileHandler(paths.logs / f"train-rank{rank}.log", encoding="utf-8")
                    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
                    stack.callback(handler.close)
                    old_level = logger.level
                    logger.setLevel(logging.INFO)
                    stack.callback(logger.setLevel, old_level)
                    logger.addHandler(handler)
                    stack.callback(logger.removeHandler, handler)
                    entry.update(
                        _execute(kind, raw, paths, evaluation, rank, run_id, base, run / f"{label}.resolved.yaml")
                    )
                entry["status"] = "completed"
            except Exception as exc:
                entry.update(status="failed", error=str(exc))
                if rank == 0:
                    write_json(run / "manifest.json", manifest)
                raise
            run_on_main(None, lambda: write_json(run / "manifest.json", manifest))
        run_on_main(None, lambda: str(build_run_report(run)))
        return run
