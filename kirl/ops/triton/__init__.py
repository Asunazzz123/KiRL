"""Triton implementations. Import the optional compiler only on first use."""

__all__ = ["gae", "logprob_entropy", "logprob_entropy_backward"]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    from .gae import gae
    from .logprob import backward, forward

    globals().update(gae=gae, logprob_entropy=forward, logprob_entropy_backward=backward)
    return globals()[name]
