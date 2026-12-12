"""Construct profiler settings from a plain/Hydra mapping."""
from dataclasses import dataclass, field

from .basic_profiler import ProfilerConfig
from .fsdp_profiler import TorchProfilerAdapter, TorchProfilerConfig
from .nsight_profiler import NsightProfilerAdapter, NsightProfilerConfig
from .vllm_profiler import VLLMProfilerAdapter, VLLMProfilerConfig


def validate_capture_adapters(adapters):
    """Keep overlapping CUDA collectors out of a single Nsight session."""
    if not any(isinstance(adapter, NsightProfilerAdapter) for adapter in adapters):
        return
    for adapter in adapters:
        if isinstance(adapter, TorchProfilerAdapter) and "cuda" in adapter.config.activities:
            raise ValueError("Collect Nsight and torch CUDA traces in separate runs")
        if isinstance(adapter, VLLMProfilerAdapter) and adapter.config.profiler == "torch":
            raise ValueError("Collect Nsight and vLLM torch traces in separate runs")


@dataclass(frozen=True)
class ProfilerSettings:
    global_config: ProfilerConfig = field(default_factory=ProfilerConfig)
    torch: TorchProfilerConfig = field(default_factory=TorchProfilerConfig)
    vllm: VLLMProfilerConfig = field(default_factory=VLLMProfilerConfig)
    nsight: NsightProfilerConfig = field(default_factory=NsightProfilerConfig)

    def __post_init__(self):
        if self.nsight.enabled and self.global_config.mode == "trace":
            rank = self.nsight.capture_rank
            if rank is not None and not self.global_config.selects_rank(rank):
                raise ValueError("nsight.capture_rank must be selected by the global profiler policy")
            if self.vllm.profiler == "torch":
                raise ValueError("Collect Nsight and vLLM torch traces in separate runs")

    def global_adapters(self):
        """Build process-level adapters without creating a training or inference engine."""
        if self.nsight.enabled and self.global_config.mode == "trace":
            return (NsightProfilerAdapter(self.nsight),)
        return ()

    @classmethod
    def from_mapping(cls, mapping):
        unknown = set(mapping) - {"global", "torch", "vllm", "nsight"}
        if unknown:
            raise ValueError(f"Unknown profiler sections: {sorted(unknown)}")
        global_config = dict(mapping.get("global", {}))
        for name in ("ranks", "trace_iterations"):
            if name in global_config:
                global_config[name] = tuple(global_config[name])
        torch_config = dict(mapping.get("torch", {}))
        if "activities" in torch_config:
            torch_config["activities"] = tuple(torch_config["activities"])
        return cls(
            global_config=ProfilerConfig(**global_config),
            torch=TorchProfilerConfig(**torch_config),
            vllm=VLLMProfilerConfig(**dict(mapping.get("vllm", {}))),
            nsight=NsightProfilerConfig(**dict(mapping.get("nsight", {}))),
        )
