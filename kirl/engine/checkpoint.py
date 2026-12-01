"""HF model exports and metadata; full resume checkpoints belong to Trainer.

An export contains weights/config/tokenizer, not optimizer, scheduler or RNG
state. Resume also requires reconstructing the original frozen reference policy.
"""

from __future__ import annotations

import json
import shutil
from tempfile import mkdtemp
from pathlib import Path
from typing import Any, Callable, TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from transformers import Trainer

from ..utils.logging import Log

logger = Log.get_logger(__name__, role="checkpoint")

_METADATA_FILE = "kirl_metadata.json"
_KIRL_VERSION = "0.1.0"
_T = TypeVar("_T")


def run_on_main(trainer: Trainer | None, action: Callable[[], _T]) -> _T | None:
    """Run a small serializable action on rank zero; all ranks must call.

    Its result or a caught Python exception is broadcast before anyone proceeds.
    A dead process or failed collective still requires the launcher's timeout.
    """
    import torch.distributed as dist

    # Stage 3: communicate write failures instead of stranding peers at a barrier.
    distributed = dist.is_available() and dist.is_initialized()
    main = dist.get_rank() == 0 if distributed else (trainer is None or trainer.is_world_process_zero())
    result: list[Any] = [None]
    if main:
        try:
            result[0] = (True, action())
        except Exception as exc:
            result[0] = (False, f"{type(exc).__name__}: {exc}")
    if distributed:
        dist.broadcast_object_list(result, src=0)
    if result[0] is None:
        return None
    ok, value = result[0]
    if not ok:
        raise RuntimeError(f"Main-rank artifact operation failed: {value}")
    return value


def _validate_hf_export(path: Path, *, tokenizer_required: bool) -> None:
    """Validate the complete shard inventory without materializing large weights."""
    config_path = path / "config.json"
    if not config_path.is_file():
        raise RuntimeError("Model export is missing config.json")
    json.loads(config_path.read_text(encoding="utf-8"))
    indices = list(path.glob("*.index.json"))
    if indices:
        for index in indices:
            mapping = json.loads(index.read_text(encoding="utf-8")).get("weight_map", {})
            if not mapping:
                raise RuntimeError(f"Empty weight index: {index.name}")
            for name in set(mapping.values()):
                shard = path / name
                if shard.parent.resolve() != path.resolve() or not shard.is_file() or not shard.stat().st_size:
                    raise RuntimeError(f"Missing or invalid weight shard: {name}")
    elif not any(p.is_file() and p.stat().st_size for p in
                 (path / "model.safetensors", path / "pytorch_model.bin")):
        raise RuntimeError("Model export has no complete weight file or shard index")
    if tokenizer_required and not (path / "tokenizer_config.json").is_file():
        raise RuntimeError("Model export is missing tokenizer_config.json")


def export_hf_model(
    trainer: Trainer,
    destination: str | Path,
    *,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Export a live single-device/DDP/FSDP1/FSDP2 Trainer as a HF model.

    Every training rank must enter. The destination must be shared by all ranks.
    Existing exported models are not overwritten; use a new directory per step.
    Unrelated files (such as Trainer logs/checkpoints) may already be present.
    Metadata is opaque caller data; reserved artifact fields are written here.

    The full state is gathered before rank-zero serialization, so serialization
    errors can be broadcast without Trainer's internal save barriers. FSDP
    plugin settings are restored even when gathering or writing raises.
    """
    if getattr(trainer, "is_deepspeed_enabled", False):
        raise NotImplementedError("HF export supports single device, DDP and FSDP1/FSDP2, not DeepSpeed")
    destination = Path(destination).expanduser().resolve()
    plugin = getattr(trainer.accelerator.state, "fsdp_plugin", None) if trainer.is_fsdp_enabled else None
    saved = {name: getattr(plugin, name) for name in
             ("state_dict_type", "state_dict_config", "optim_state_dict_config")
             if plugin is not None and hasattr(plugin, name)}
    staging: Path | None = None

    def prepare() -> str:
        # Stage 3: never mistake stale files from a previous export for success.
        if destination.exists() and (
            (destination / "config.json").exists() or (destination / _METADATA_FILE).exists()
            or any(destination.glob("model*.safetensors")) or any(destination.glob("pytorch_model*"))
        ):
            raise FileExistsError(f"Existing model export at {destination}; choose a new export directory")
        destination.parent.mkdir(parents=True, exist_ok=True)
        return mkdtemp(prefix=f".{destination.name}.export-", dir=destination.parent)

    try:
        staging = Path(run_on_main(trainer, prepare))
        # Stage 3: every rank gathers; only the serializer below writes files.
        if plugin is not None:
            plugin.set_state_dict_type("FULL_STATE_DICT")
        weights = trainer.accelerator.get_state_dict(trainer.model_wrapped)

        def write() -> None:
            # Trainer._save is serialization only, unlike save_model's FSDP path.
            trainer._save(str(staging), state_dict=weights)
            tokenizer = getattr(trainer, "processing_class", None)
            _validate_hf_export(staging, tokenizer_required=tokenizer is not None)
            manifest = dict(metadata or {})
            manifest.update(artifact_type="hf_model_export", complete=True,
                            kirl_version=_KIRL_VERSION, step=trainer.state.global_step)
            (staging / _METADATA_FILE).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            if not destination.exists():
                staging.rename(destination)
            else:
                # Existing Trainer output directories retain logs/resume checkpoints.
                # Install the completion marker last, only after every artifact moved.
                for artifact in staging.iterdir():
                    if artifact.name != _METADATA_FILE:
                        artifact.replace(destination / artifact.name)
                (staging / _METADATA_FILE).replace(destination / _METADATA_FILE)

        run_on_main(trainer, write)
        return destination
    finally:
        # Stage 3: restore objects as well as the state-dict enum; preserve identity.
        if plugin is not None:
            for name, value in saved.items():
                setattr(plugin, name, value)
        if staging is not None and trainer.is_world_process_zero():
            shutil.rmtree(staging, ignore_errors=True)

# Registry: algo name → set of required metadata keys beyond the base set.
# Base keys are always written: algo, step, metrics, kirl_version.
_ALGO_EXTRA_KEYS: dict[str, set[str]] = {
    "grpo": {"algo_config", "generation_config"},
    "ppo":  {"algo_config", "generation_config"},
    "dpo":  {"algo_config"},
    "sft":  set(),
}


class CheckpointManager:
    """Export models with KiRL metadata and track a caller-supplied best metric.

    ``save`` is an HF export, not a complete training-resume checkpoint. Full
    optimizer/scheduler/RNG checkpoints remain owned by HuggingFace Trainer.

    Args:
        trainer: The active Trainer (or subclass) instance.
        algo: Algorithm name, must be registered in ``registry.yaml``.
        algo_config: Algorithm hyperparameters dict (e.g. ``GRPOTrainer.algo_config``).
        generation_config: Generation hyperparameters dict, or ``None`` for non-RL.
        metric_for_best: Metric key used to track the best checkpoint.
        greater_is_better: Whether a higher metric value is better.
    """

    def __init__(
        self,
        trainer: Trainer,
        *,
        algo: str,
        algo_config: dict[str, Any],
        generation_config: dict[str, Any] | None = None,
        metric_for_best: str = "reward/mean",
        greater_is_better: bool = True,
    ) -> None:
        import yaml as _yaml
        _registry_path = Path(__file__).parent.parent / "config" / "registry.yaml"
        _reg: dict[str, list[str]] = _yaml.safe_load(_registry_path.read_text(encoding="utf-8"))

        if algo not in _reg.get("checkpoint", []):
            raise ValueError(
                f"Unknown checkpoint algo {algo!r}. "
                f"Registered: {_reg.get('checkpoint', [])}"
            )
        self._trainer = trainer
        self._algo = algo
        self._algo_config = algo_config
        self._generation_config = generation_config
        self._metric_for_best = metric_for_best
        self._greater_is_better = greater_is_better
        self._best_metric: float | None = None
        self._best_path: Path | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def save(
        self,
        output_dir: str | Path,
        step: int,
        metrics: dict[str, float],
    ) -> Path:
        """Export a model to ``output_dir`` and update best-checkpoint tracking.

        All ranks must enter. Writes weights + tokenizer and KiRL metadata;
        does not save optimizer/scheduler/RNG state for training continuation.

        Args:
            output_dir: Directory to write this checkpoint into.
            step: Current global training step.
            metrics: Dict of scalar metrics for this checkpoint.

        Returns:
            Resolved path to the checkpoint directory.
        """
        # Stage 3: share one rank-safe export implementation with the pipeline.
        metadata = self._build_metadata(step, metrics)
        path = export_hf_model(self._trainer, output_dir, metadata=metadata)

        self._update_best(path, metrics)
        logger.info(
            "Checkpoint saved algo=%s step=%d path=%s",
            self._algo, step, path,
            extra={"event": "checkpoint.save", "phase": "checkpoint", "step": step},
        )
        return path

    def load_metadata(self, checkpoint_dir: str | Path) -> dict[str, Any]:
        """Read ``kirl_metadata.json`` from a checkpoint directory.

        Args:
            checkpoint_dir: Path to a checkpoint directory created by ``save``.

        Returns:
            The metadata dict as written by ``save``.

        Raises:
            FileNotFoundError: If the metadata file is absent.
            ValueError: If the file exists but cannot be parsed as JSON.
        """
        meta_path = Path(checkpoint_dir) / _METADATA_FILE
        if not meta_path.exists():
            raise FileNotFoundError(
                f"No KiRL metadata found at {meta_path}. "
                "This checkpoint may have been created by a different system."
            )
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Corrupt metadata file at {meta_path}") from exc
        logger.debug(
            "Loaded metadata algo=%s step=%s from %s",
            meta.get("algo"), meta.get("step"), meta_path,
            extra={"event": "checkpoint.load", "phase": "checkpoint"},
        )
        return meta

    @property
    def best_checkpoint(self) -> Path | None:
        """Path to the best checkpoint seen so far, or ``None`` if none saved yet."""
        return self._best_path

    def copy_best(self, dest: str | Path) -> Path | None:
        """Copy the best checkpoint to ``dest``.

        Args:
            dest: Destination directory (created if absent).

        Returns:
            Resolved destination path, or ``None`` if no best checkpoint exists.
        """
        if self._best_path is None:
            return None
        dest = Path(dest).resolve()
        # Stage 3: only rank zero copies; never delete an existing destination.
        run_on_main(self._trainer, lambda: shutil.copytree(self._best_path, dest))
        return dest

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_metadata(self, step: int, metrics: dict[str, float]) -> dict[str, Any]:
        base: dict[str, Any] = {
            "kirl_version": _KIRL_VERSION,
            "algo": self._algo,
            "step": step,
            "metrics": {k: float(v) for k, v in metrics.items()},
        }
        extra_keys = _ALGO_EXTRA_KEYS.get(self._algo, set())
        if "algo_config" in extra_keys:
            base["algo_config"] = dict(self._algo_config)
        if "generation_config" in extra_keys and self._generation_config is not None:
            base["generation_config"] = dict(self._generation_config)
        return base

    def _update_best(self, path: Path, metrics: dict[str, float]) -> None:
        value = metrics.get(self._metric_for_best)
        if value is None:
            return
        if self._best_metric is None:
            is_better = True
        elif self._greater_is_better:
            is_better = value > self._best_metric
        else:
            is_better = value < self._best_metric
        if is_better:
            self._best_metric = value
            self._best_path = path
            logger.info(
                "New best checkpoint metric=%s value=%.4f path=%s",
                self._metric_for_best, value, path,
                extra={"event": "checkpoint.best_update", "phase": "checkpoint"},
            )
