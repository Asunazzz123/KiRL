"""Instrument a copy of the previous benchmark with a third-step NVTX trigger."""

from pathlib import Path
from shutil import copy2, copytree

base = Path.cwd().parent
assert (base / "kirl.sh").is_file()
copytree(base / "kirl", "kirl")
copy2(base / "kirl.sh", "kirl.sh")
Path("train.jsonl").symlink_to(base / "train.jsonl")
src = (base / "run_kirl.py").read_text()
assert src.count("class Timing(Audit):") == 1
src = src.replace(
    "class Timing(Audit):",
    """
from contextlib import contextmanager
import time


class Timing(Audit):
    @staticmethod
    def _begin_actor(module, inputs):
        kind = "grad" if torch.is_grad_enabled() else "no_grad"
        torch.cuda.nvtx.range_push("stage/actor/" + kind)

    @staticmethod
    def _end_actor(module, inputs, output):
        torch.cuda.nvtx.range_pop()

    def on_step_begin(self, args, state, control, **kwargs):
        if state.global_step == 2:
            if self.trainer.algo_config.get("recompute_old_log_probs"):
                actor = self.trainer.model
                if isinstance(self.trainer, PPOTrainer):
                    actor = actor.actor
                self._actor_hooks = [
                    actor.register_forward_pre_hook(self._begin_actor),
                    actor.register_forward_hook(self._end_actor, always_call=True),
                ]
            torch.cuda.synchronize()
            dist.barrier()
            if dist.get_rank() == 0:
                torch.cuda.nvtx.range_push("GSM8K_CAPTURE")
                # Allow the other processes to enable CUPTI/NVTX before rank 1 starts.
                time.sleep(0.25)
            dist.barrier()
            torch.cuda.nvtx.range_push(f"bench/kirl/{self.logging_context['algorithm']}/step3/rank{dist.get_rank()}")
        super().on_step_begin(args, state, control, **kwargs)

    def on_step_end(self, args, state, control, **kwargs):
        super().on_step_end(args, state, control, **kwargs)
        if self.step_id == 3:
            for handle in getattr(self, "_actor_hooks", ()):
                handle.remove()
            torch.cuda.nvtx.range_pop()
            dist.barrier()
            torch.cuda.synchronize()
            if dist.get_rank() == 0:
                time.sleep(0.15)
                torch.cuda.nvtx.range_pop()

    @contextmanager
    def stage(self, name):
        if self.step_id == 3 and name in self.phases:
            with torch.cuda.nvtx.range("stage/" + name), super().stage(name):
                yield
        else:
            with super().stage(name):
                yield

""",
)
Path("run_kirl.py").write_text(src)
