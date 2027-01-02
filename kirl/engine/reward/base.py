"""Reserved execution interface for KiRL-managed reward models."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ...reward.protocol import RewardInput, Score


class RewardModelBackend:
    """One model replica. No device allocation or inference is implemented yet."""

    def load(self) -> None:
        raise NotImplementedError("Reward model loading is reserved")

    def score(self, samples: Sequence[RewardInput]) -> list[Score]:
        raise NotImplementedError("Reward model inference is reserved")

    def sleep(self) -> None:
        raise NotImplementedError("Reward model offload is reserved")

    def wake_up(self) -> None:
        raise NotImplementedError("Reward model activation is reserved")

    def close(self) -> None:
        raise NotImplementedError("Reward model teardown is reserved")
