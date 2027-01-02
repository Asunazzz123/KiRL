"""Reserved reward model backends. Importing this package loads no models."""

from .base import RewardModelBackend


class HFRewardModelBackend(RewardModelBackend):
    """Reserved for discriminative Hugging Face reward models."""


class VLLMRewardModelBackend(RewardModelBackend):
    """Reserved for generative judges with their own inference instance."""


class RemoteRewardModelBackend(RewardModelBackend):
    """Reserved for managed remote replicas, separate from the HTTP scorer."""


__all__ = ["HFRewardModelBackend", "RemoteRewardModelBackend", "RewardModelBackend", "VLLMRewardModelBackend"]
