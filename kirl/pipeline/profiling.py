"""Scope profiling captures to a Trainer optimizer step."""

import sys

from transformers import TrainerCallback


class StepProfile(TrainerCallback):
    def __init__(self, trainer):
        self.trainer = trainer
        self.window = None

    def on_step_begin(self, args, state, control, **kwargs):
        probe = self.trainer._probe
        probe.step(state.global_step)
        self.window = probe.iteration(
            state.global_step,
            policy_version=getattr(getattr(self.trainer, "_generation_backend", None), "version", None),
        )
        self.window.__enter__()
        return control

    def on_step_end(self, args, state, control, **kwargs):
        self.close()
        return control

    def close(self):
        if self.window is not None:
            window, self.window = self.window, None
            window.__exit__(*sys.exc_info())
