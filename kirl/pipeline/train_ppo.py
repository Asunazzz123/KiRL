"""PPO training and task-stage entry points."""

from ..algorithms.ppo import PPOTrainer
from ..config import TrainConfig
from ..profiler import create_probe
from .online import OnlineTrainResult, _make_backend, _run_online_stage, _train_online

PPOTrainResult = OnlineTrainResult


def train_ppo(config: TrainConfig, **kwargs) -> PPOTrainResult:
    """Train PPO with caller-provided data and an optional generation backend."""
    return _train_online(config, PPOTrainer, backend_factory=_make_backend, probe_factory=create_probe, **kwargs)


run_ppo = train_ppo


def run_ppo_stage(config, model, paths, history, probe):
    return _run_online_stage(config, model, paths, history, probe, PPOTrainer, train_ppo)
