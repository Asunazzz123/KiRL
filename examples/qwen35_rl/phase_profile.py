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
        self.started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()

    def rollout_complete(self, mask):
        torch.cuda.synchronize()
        done = time.perf_counter()
        torch.distributed.barrier()
        torch.cuda.synchronize()
        self.update_start = time.perf_counter()
        self.probe.metric('rollout_seconds', done - self.started, unit='s')
        self.probe.metric('rollout_wait_seconds', self.update_start - done, unit='s')
        self.probe.metric('action_tokens', int(mask.sum().item()), unit='tokens')

    def on_optimizer_step(self, args, state, control, **kwargs):
        torch.cuda.synchronize()
        self.optimizer_end = time.perf_counter()
        self.probe.metric('update_seconds', self.optimizer_end - self.update_start, unit='s')

    def on_step_end(self, args, state, control, **kwargs):
        # Registered after the Trainer's weight publication callback.
        torch.cuda.synchronize()
        self.probe.metric('step_seconds', time.perf_counter() - self.started, unit='s')
        self.probe.metric('trainer_peak_allocated_bytes', torch.cuda.max_memory_allocated(), unit='bytes')
