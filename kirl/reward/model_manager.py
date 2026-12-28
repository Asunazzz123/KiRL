"""Reserved lifecycle and scheduling interface for reward model replicas."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ..engine.reward import RewardModelBackend
from .protocol import RewardInput, RewardOutput, RewardSession


class RewardModelManager:
    """Placeholder only. A model request must never fall back to rule-based scoring."""

    @classmethod
    def from_config(cls, config: Mapping) -> RewardModelManager:
        raise NotImplementedError(
            "KiRL-managed reward models are reserved. Use external_model for an existing HTTP scorer."
        )

    def prepare(self, backends: Sequence[RewardModelBackend]) -> None:
        raise NotImplementedError("Reward model replica preparation is reserved")

    def score(self, samples: Sequence[RewardInput]) -> RewardOutput:
        raise NotImplementedError("Reward model scoring is reserved")

    def session(self) -> RewardSession:
        raise NotImplementedError("Reward model scheduling is reserved")

    def sleep(self) -> None:
        raise NotImplementedError("Reward model sleep is reserved")

    def wake_up(self) -> None:
        raise NotImplementedError("Reward model wake-up is reserved")

    def close(self) -> None:
        raise NotImplementedError("Reward model cleanup is reserved")
