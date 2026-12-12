"""Nsight Systems ranges for a process tree launched under an external nsys session."""

import threading
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from pathlib import Path

from .records import CaptureContext, TraceArtifact

_capture_lock = threading.Lock()


@dataclass(frozen=True)
class NsightProfilerConfig:
    enabled: bool = False
    capture_rank: int | None = 0
    report_dir: str = ""

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise TypeError("nsight.enabled must be bool")
        if self.capture_rank is not None and (type(self.capture_rank) is not int or self.capture_rank < 0):
            raise ValueError("nsight.capture_rank must be a non-negative rank or None for NVTX only")
        if not isinstance(self.report_dir, str) or (self.report_dir and not self.report_dir.strip()):
            raise ValueError("nsight.report_dir must be a directory string or empty")


class NsightProfilerAdapter:
    """One rank triggers collection; each selected worker annotates its own thread."""

    name = "nsight"

    def __init__(self, config: NsightProfilerConfig | None = None):
        self.config = config or NsightProfilerConfig(enabled=True)
        self._capture: ExitStack | None = None

    def start_capture(self, context: CaptureContext) -> None:
        if not self.config.enabled:
            raise RuntimeError("Nsight profiling is disabled")
        if self._capture is not None:
            raise RuntimeError("Nsight capture already active")

        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("Nsight Systems profiling requires CUDA")
        with ExitStack() as capture:
            if context.rank == self.config.capture_rank:
                if not _capture_lock.acquire(blocking=False):
                    raise RuntimeError("Another KiRL Nsight capture is already active in this process")
                capture.callback(_capture_lock.release)
                torch.cuda.profiler.start()
                capture.callback(torch.cuda.profiler.stop)
            label = f"kirl/{context.run_id}/{context.role}/rank-{context.rank}/{context.capture_id}"
            capture.enter_context(torch.cuda.nvtx.range("{}", label))
            self._capture = capture.pop_all()

    def annotate(self, name: str):
        if self._capture is None:
            return nullcontext()
        import torch

        return torch.cuda.nvtx.range("{}", name)

    def stop_capture(self) -> list[TraceArtifact]:
        if self._capture is None:
            return []
        capture, self._capture = self._capture, None
        capture.close()
        if not self.config.report_dir:
            return []
        directory = Path(self.config.report_dir).expanduser().resolve()
        return [TraceArtifact(self.name, str(directory), "nsys_report_directory", "pending")]
