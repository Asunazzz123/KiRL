"""Single entry point for scoring from GRPO and other training algorithms."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from .manager import RewardManager
from .model_manager import RewardModelManager
from .protocol import RewardInput, RewardOutput, RewardSession


class RewardController:
    """Route a scoring window to one function manager or one model manager."""

    def __init__(self, manager: RewardManager | RewardModelManager):
        if not isinstance(manager, (RewardManager, RewardModelManager)):
            raise TypeError("Expected RewardManager or RewardModelManager")
        self.manager = manager

    @classmethod
    def from_config(cls, config: Mapping, *, reward_fn=None) -> RewardController:
        model = config.get("model")
        if model is not None or config.get("type") == "model":
            if config.get("functions") or reward_fn is not None:
                raise ValueError("Choose either a managed reward model or reward functions")
            return cls(RewardModelManager.from_config(model or {}))
        if reward_fn is None:
            return cls(RewardManager.from_config(config))
        if config.get("functions"):
            raise ValueError("Choose either reward_fn or reward.functions")
        return cls.wrap(reward_fn, aggregation=config.get("aggregation", "mean"), workers=config.get("workers", 0))

    @classmethod
    def wrap(cls, source, **options) -> RewardController:
        if isinstance(source, cls):
            return source
        if isinstance(source, (RewardManager, RewardModelManager)):
            return cls(source)
        return cls(RewardManager.from_functions(source, **options))

    @property
    def asynchronous(self) -> bool:
        return isinstance(self.manager, RewardManager) and self.manager.workers > 0

    def score(self, samples: Sequence[RewardInput]) -> RewardOutput:
        return self.manager.score(samples)

    def session(self) -> RewardSession:
        return self.manager.session()

    def checkpoint_contract(self) -> dict:
        """Keep existing function checkpoints compatible and reject unimplemented model runs early."""
        if isinstance(self.manager, RewardModelManager):
            raise NotImplementedError("Reward model checkpointing is reserved")
        return {
            "aggregation": self.manager.aggregation,
            "terms": [
                {"name": t.name, "mode": t.mode, "weight": t.weight, "kwargs": t.kwargs} for t in self.manager.terms
            ],
        }
