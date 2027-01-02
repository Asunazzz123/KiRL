"""Reward dispatch, validation and aggregation, independent of trainers and torch."""

import inspect
import math
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
from numbers import Real

from .protocol import RewardInput, RewardOutput, RewardTerm
from .registry import resolve_reward
from .reward.math_reward import math_accuracy_reward


def _check_scores(term, values, count):
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)) or len(values) != count:
        raise ValueError(f"{term.name} must return {count} scores in input order")
    for i, value in enumerate(values):
        if value is not None and (not isinstance(value, Real) or not math.isfinite(value)):
            raise ValueError(f"{term.name}[{i}] must be finite or None, got {value!r}")
    return [float(v) if v is not None else None for v in values]


class RewardManager:
    def __init__(self, terms: Sequence[RewardTerm], *, aggregation="mean", workers=0):
        self.terms = tuple(terms)
        self.aggregation = aggregation
        self.workers = workers
        if not self.terms or len({t.name for t in self.terms}) != len(self.terms):
            raise ValueError("Reward functions must be nonempty and uniquely named")
        if aggregation not in ("mean", "weighted_sum"):
            raise ValueError("reward.aggregation must be mean or weighted_sum")
        if type(workers) is not int or workers < 0:
            raise ValueError("reward.workers must be a nonnegative integer")
        for t in self.terms:
            if not t.name or t.mode not in ("batch", "sample", "group") or not callable(t.fn):
                raise ValueError(f"Invalid reward term {t.name!r}")
            if not math.isfinite(t.weight) or (aggregation == "mean" and t.weight != 1):
                raise ValueError("Use finite weights and aggregation=weighted_sum for non-unit weights")
            fn = t.fn.func if isinstance(t.fn, partial) else t.fn
            if workers and fn is math_accuracy_reward:
                raise ValueError("math_reward requires the main thread. Set reward.workers=0")
            if inspect.iscoroutinefunction(t.fn):
                raise TypeError("Use synchronous scorers with reward.workers for concurrent execution")
            try:
                signature = inspect.signature(t.fn)
            except (ValueError, TypeError):
                continue  # Some native callables do not expose a signature.
            try:
                signature.bind(*([None] * (2 if t.mode == "batch" else 1)), **t.kwargs)
            except TypeError as exc:
                raise TypeError(f"Invalid arguments for reward {t.name}: {exc}") from exc

    @classmethod
    def from_config(cls, config):
        if config.get("model") is not None or config.get("type") == "model":
            raise NotImplementedError("Managed models are reserved for RewardController")
        entries = config.get("functions") or [{"name": config["type"]}]
        return cls(
            [resolve_reward(**entry) for entry in entries],
            aggregation=config.get("aggregation", "mean"),
            workers=config.get("workers", 0),
        )

    @classmethod
    def from_functions(cls, functions, **options):
        if isinstance(functions, cls):
            return functions
        if functions is None:
            raise ValueError("reward_fn is required")
        terms = []
        used = set()
        for i, fn in enumerate([functions] if callable(functions) else functions):
            if not callable(fn):
                raise TypeError(f"reward_fn[{i}] must be callable")
            name = getattr(fn, "__name__", type(fn).__name__)
            while name in used:
                name += f"_{i}"
            used.add(name)
            terms.append(RewardTerm(name, fn))
        return cls(terms, **options)

    @staticmethod
    def _run(term, samples):
        if term.mode == "batch":
            values = term.fn([s.completion for s in samples], [s.solution for s in samples], **term.kwargs)
        elif term.mode == "sample":
            values = [term.fn(s, **term.kwargs) for s in samples]
        else:
            groups = defaultdict(list)
            for i, sample in enumerate(samples):
                groups[sample.group_id].append(i)
            values = [None] * len(samples)
            for indices in groups.values():
                result = term.fn([samples[i] for i in indices], **term.kwargs)
                for i, score in zip(indices, _check_scores(term, result, len(indices)), strict=True):
                    values[i] = score
        return _check_scores(term, values, len(samples))

    def score(self, samples: Sequence[RewardInput]) -> RewardOutput:
        if not samples:
            raise ValueError("Cannot score an empty batch")
        if len({(s.group_id, s.sample_id) for s in samples}) != len(samples):
            raise ValueError("Duplicate (group_id, sample_id) in reward batch")
        components = {t.name: self._run(t, samples) for t in self.terms}
        scores = []
        for i in range(len(samples)):
            valid = [t.weight * components[t.name][i] for t in self.terms if components[t.name][i] is not None]
            score = sum(valid) / len(valid) if valid and self.aggregation == "mean" else float(sum(valid))
            if not math.isfinite(score):
                raise ValueError(f"Non-finite aggregate reward at index {i}")
            scores.append(score)
        return RewardOutput(scores, components)

    @contextmanager
    def session(self):
        """Yield submit(samples) -> Future. Join all work before leaving the round."""
        if self.workers:
            with ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="kirl-reward") as pool:
                yield partial(pool.submit, self.score)
        else:

            def submit(samples):
                result = Future()
                result.set_result(self.score(samples))
                return result

            yield submit
