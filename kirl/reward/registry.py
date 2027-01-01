"""In-process scorer registry. Configuration only selects registered callables."""

from .model.remote import remote_reward
from .protocol import Mode, RewardTerm
from .reward.format_reward import format_reward
from .reward.gsm8k_reward import gsm8k_reward
from .reward.length_reward import length_reward
from .reward.math_reward import math_accuracy_reward

_REGISTRY = {}


def register_reward(name: str, fn, *, mode: Mode = "batch"):
    if not isinstance(name, str) or not name.strip() or name in _REGISTRY:
        raise ValueError(f"Empty or duplicate reward name: {name!r}")
    if not callable(fn) or mode not in ("batch", "sample", "group"):
        raise ValueError(f"Invalid reward function or mode for {name}")
    _REGISTRY[name] = (fn, mode)


def resolve_reward(name: str, *, weight=1.0, kwargs=None) -> RewardTerm:
    if name not in _REGISTRY:
        raise ValueError(f"Unknown reward {name!r}. Registered names: {sorted(_REGISTRY)}")
    fn, mode = _REGISTRY[name]
    return RewardTerm(name, fn, weight, mode, dict(kwargs or {}))


register_reward("gsm8k_reward", gsm8k_reward)
register_reward("math_reward", math_accuracy_reward)
register_reward("format_reward", format_reward)
register_reward("length_reward", length_reward, mode="sample")
register_reward("external_model", remote_reward)
