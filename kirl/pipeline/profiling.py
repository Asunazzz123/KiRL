"""Select one trace collector for each pipeline run."""

from ..profiler import ProfilerSettings, TorchProfilerAdapter


def pipeline_adapters(settings: ProfilerSettings):
    if settings.nsight.enabled:
        return ()
    return (TorchProfilerAdapter(settings.torch),)
