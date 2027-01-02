"""GRPO training and task-stage entry points."""

from ..algorithms.grpo import GRPOTrainer
from ..config import TrainConfig
from ..profiler import create_probe
from .online import OnlineTrainResult, _make_backend, _run_online_stage, _train_online

GRPOTrainResult = OnlineTrainResult


def train_grpo(config: TrainConfig, **kwargs) -> GRPOTrainResult:
    """Train GRPO with caller-provided data and an optional generation backend."""
    return _train_online(config, GRPOTrainer, backend_factory=_make_backend, probe_factory=create_probe, **kwargs)


run_grpo = train_grpo


def run_grpo_stage(config, model, paths, history, probe):
    return _run_online_stage(config, model, paths, history, probe, GRPOTrainer, train_grpo)
