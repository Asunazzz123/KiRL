"""Synchronous RL rounds. No dependency on Trainer, torch or a serving backend."""

from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from typing import Generic, Protocol, TypeVar

Batch = TypeVar("Batch")
Result = TypeVar("Result")

# A callback may request a later action, e.g. saving after evaluation.
ROUND_ACTIONS = ("log", "evaluate", "save")


@dataclass(frozen=True)
class RLState:
    """Completed rounds, committed updates, published revisions and global completions."""

    round_id: int = 0
    optimizer_step: int = 0
    policy_version: int = 0
    consumed_samples: int = 0

    def __post_init__(self):
        if any(type(n) is not int or n < 0 for n in vars(self).values()):
            raise ValueError("RL counters must be non-negative integers")
        if not self.policy_version <= self.optimizer_step <= self.round_id + 1:
            raise ValueError("Inconsistent synchronous RL counters")

    def validate_completed(self):
        if self.policy_version != self.optimizer_step or self.optimizer_step > self.round_id:
            raise ValueError("Only completed rounds can be restored")


@dataclass(frozen=True)
class ControllerSnapshot:
    """Worker-side read access for callbacks, metrics, evaluation and checkpoints."""

    state: RLState
    pid: int | None = None
    phase: str = "idle"

    def checkpoint(self) -> RLState:
        if self.phase != "idle":
            raise RuntimeError(f"Expected RL phase idle, got {self.phase}")
        self.state.validate_completed()
        return self.state


class TrainingGroup(Protocol):
    """Coarse operations. The group owns the windows, experience and device work."""

    def start(self) -> bool: ...
    def prepare_window(self, state: RLState) -> bool: ...
    def collect(self) -> int: ...
    def update(self) -> bool: ...
    def publish(self) -> None: ...
    def commit(self, state: RLState) -> bool: ...
    def end(self) -> None: ...


class RLController(Generic[Batch]):
    """One collection and one optimizer attempt per round, possibly many microbatches.

    A failed operation leaves the controller blocked. Recover from a completed
    checkpoint instead of replaying a possibly partial update or publication.
    """

    def __init__(self, state: RLState | None = None):
        state = state or RLState()
        state.validate_completed()
        self.state = state
        self.phase = "idle"
        self._pending: deque[Batch] = deque()

    def _require(self, phase: str):
        if self.phase != phase:
            raise RuntimeError(f"Expected RL phase {phase}, got {self.phase}")

    def collect(self, prepare: Callable[[RLState], Iterable[Batch]]) -> None:
        self._require("idle")
        self.phase = "collecting"
        self._pending.extend(prepare(self.state))
        if not self._pending:
            raise ValueError("Empty RL round")
        self.phase = "updating"

    def microbatch(self, train: Callable[[Batch], Result], *, samples: int) -> Result:
        self._require("updating")
        if samples <= 0:
            raise ValueError("Expected a positive global completion count")
        self.phase = "training"
        result = train(self._pending.popleft())
        self.state = replace(self.state, consumed_samples=self.state.consumed_samples + samples)
        self.phase = "updating" if self._pending else "optimizer"
        return result

    def finish(self, *, skipped: bool, publish: Callable[[], None]) -> None:
        self._require("optimizer")
        if not skipped:
            self.phase = "publishing"
            self.state = replace(self.state, optimizer_step=self.state.optimizer_step + 1)
            publish()
            self.state = replace(self.state, policy_version=self.state.policy_version + 1)
        self.state = replace(self.state, round_id=self.state.round_id + 1)
        self.phase = "idle"

    def checkpoint(self) -> RLState:
        self._require("idle")
        return self.state

    def fit_group(self, group: TrainingGroup, max_rounds: int) -> RLState:
        """One CPU driver. Workers exchange only control messages and metadata."""
        self._require("idle")
        stop = group.start()
        while not stop and self.state.round_id < max_rounds:
            if not group.prepare_window(self.state):
                break
            self.phase = "collecting"
            samples = group.collect()
            if samples <= 0:
                raise ValueError("Empty RL round")
            self.phase = "training"
            skipped = group.update()
            self.state = replace(self.state, consumed_samples=self.state.consumed_samples + samples)
            self.phase = "optimizer"
            self.finish(skipped=skipped, publish=group.publish)
            stop = group.commit(self.checkpoint())
        group.end()
        return self.checkpoint()

    def fit(self, runtime):
        """Drive synchronous rounds. Runtime supplies device and data operations."""
        self._require("idle")
        runtime.start()
        for window in runtime.windows():
            if self.state.round_id >= runtime.max_rounds or runtime.control.should_training_stop:
                break
            with runtime.round_context(self.state):
                loss = self.run_round(runtime, window)
            runtime.after_round(loss)
            if self.state.round_id >= runtime.max_rounds or runtime.control.should_training_stop:
                break
        return runtime.end()

    def run_round(self, runtime, window):
        runtime.begin_round()
        self.collect(lambda state: runtime.collect(window, state))
        if len(self._pending) != len(window):
            raise RuntimeError("Expected one experience batch per microbatch")
        loss = 0
        for i in range(len(window)):
            last = i + 1 == len(window)
            samples = runtime.sample_count(self._pending[0])
            loss += self.microbatch(
                lambda batch, last=last: runtime.backward(batch, len(window), last), samples=samples
            )
            if not last:
                runtime.event("on_substep_end")
        skipped = runtime.optimizer_step()
        self.finish(skipped=skipped, publish=runtime.publisher.publish)
        runtime.finish_round()
        return loss
