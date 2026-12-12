"""Per-rank host wall times at synchronized boundaries for the two-GPU benchmark."""
import time

import torch
from transformers import TrainerCallback


class PhaseTiming(TrainerCallback):
    def __init__(self, probe):
        self.probe = probe

    def on_step_begin(self, args, state, control, **kwargs):
        torch.cuda.synchronize()
        torch.distributed.barrier()
        self.probe.step(state.global_step)
        self.started = self.microbatch_start = time.perf_counter()
        self.rollout = self.wait = 0.0
        self.action_tokens = 0
        torch.cuda.reset_peak_memory_stats()

    def rollout_complete(self, mask):
        torch.cuda.synchronize()
        done = time.perf_counter()
        torch.distributed.barrier()
        torch.cuda.synchronize()
        update_start = time.perf_counter()
        self.rollout += done - self.microbatch_start
        self.wait += update_start - done
        self.action_tokens += int(mask.sum().item())

    def on_substep_end(self, args, state, control, **kwargs):
        torch.cuda.synchronize()
        self.microbatch_start = time.perf_counter()

    def on_optimizer_step(self, args, state, control, **kwargs):
        torch.cuda.synchronize()
        optimizer_end = time.perf_counter()
        self.probe.metric('rollout_seconds', self.rollout, unit='s')
        self.probe.metric('rollout_wait_seconds', self.wait, unit='s')
        self.probe.metric('action_tokens', self.action_tokens, unit='tokens')
        self.probe.metric('update_seconds', optimizer_end - self.started - self.rollout - self.wait, unit='s')

    def on_step_end(self, args, state, control, **kwargs):
        # Registered after the Trainer's weight publication callback.
        torch.cuda.synchronize()
        self.probe.metric('step_seconds', time.perf_counter() - self.started, unit='s')
        self.probe.metric('trainer_peak_allocated_bytes', torch.cuda.max_memory_allocated(), unit='bytes')
