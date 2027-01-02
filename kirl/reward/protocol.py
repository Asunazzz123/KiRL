"""CPU-side reward data. IDs are local to one scoring batch."""

from collections.abc import Callable, Sequence
from concurrent.futures import Future
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import Any, Literal

Score = float | None
RewardFunc = Callable[..., list[Score]]
Mode = Literal["batch", "sample", "group"]


@dataclass(frozen=True)
class RewardInput:
    prompt: str
    completion: str
    solution: str
    group_id: int
    sample_id: int
    token_ids: tuple[int, ...] = ()


@dataclass(frozen=True)
class RewardTerm:
    name: str
    fn: Callable
    weight: float = 1.0
    mode: Mode = "batch"
    kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RewardOutput:
    scores: list[float]
    components: dict[str, list[Score]]

    def metrics(self):
        """Yield (name, value, count) for correct merging across uneven batches."""
        for name, scores in self.components.items():
            valid = [v for v in scores if v is not None]
            yield f"reward/{name}/coverage", len(valid) / len(scores), len(scores)
            if valid:
                yield f"reward/{name}/mean", sum(valid) / len(valid), len(valid)


RewardSession = AbstractContextManager[Callable[[Sequence[RewardInput]], Future[RewardOutput]]]
