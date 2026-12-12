"""Exercise the Nsight control API with CPU-only CUDA/NVTX stand-ins."""

from pathlib import Path

import pytest

from kirl.profiler import (
    NsightProfilerAdapter,
    NsightProfilerConfig,
    ProfilerConfig,
    ProfilerSettings,
    TorchProfilerAdapter,
    TorchProfilerConfig,
    build_report,
    create_probe,
)


@pytest.fixture
def cuda_calls(monkeypatch):
    torch = pytest.importorskip("torch")
    events = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda.profiler, "start", lambda: events.append("start"))
    monkeypatch.setattr(torch.cuda.profiler, "stop", lambda: events.append("stop"))
    monkeypatch.setattr(torch.cuda.nvtx, "range_push", events.append)
    monkeypatch.setattr(torch.cuda.nvtx, "range_pop", lambda: events.append("pop"))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: pytest.fail("unexpected GPU fence"))
    return events


def test_nsight_preset(tmp_path):
    hydra = pytest.importorskip("hydra")
    from kirl.config import register_configs, resolve_train_config

    register_configs()
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    with hydra.initialize_config_dir(config_dir=str(config_dir), version_base="1.3"):
        config = hydra.compose(config_name="train", overrides=["profiler=nsight", "profiler.nsight.report_dir=reports"])
    settings = resolve_train_config(config, base_dir=tmp_path, output_dir=tmp_path / "run").profiler
    assert settings.nsight.enabled
    assert settings.nsight.report_dir == str((tmp_path / "reports").resolve())
    assert settings.global_config.trace_iterations == (2,)
    assert settings.global_config.all_ranks
    assert settings.vllm.profiler is None
    with create_probe(settings, run_id="preset") as probe:
        assert [adapter.name for adapter in probe.adapters] == ["nsight"]


@pytest.mark.parametrize("rank", [-1, True, "0"])
def test_invalid_capture_rank(rank):
    with pytest.raises(ValueError, match="capture_rank"):
        NsightProfilerConfig(capture_rank=rank)


def test_control_rank_and_collector_conflicts(tmp_path):
    policy = ProfilerConfig(mode="trace", trace_iterations=(0,), output_dir=str(tmp_path))
    with pytest.raises(ValueError, match="capture_rank"):
        ProfilerSettings(global_config=policy, nsight=NsightProfilerConfig(enabled=True, capture_rank=1))
    cuda_trace = TorchProfilerAdapter(TorchProfilerConfig(activities=("cuda",)))
    with pytest.raises(ValueError, match="separate runs"):
        create_probe(policy, run_id="conflict", adapters=[NsightProfilerAdapter(), cuda_trace])
    assert not list(tmp_path.iterdir())


def test_nsight_global_windows_and_nvtx_only_ranks(tmp_path, cuda_calls):
    settings = ProfilerSettings.from_mapping(
        {
            "global": {"mode": "trace", "trace_iterations": [1, 3], "ranks": [0, 1], "output_dir": str(tmp_path)},
            "nsight": {"enabled": True, "capture_rank": 1, "report_dir": str(tmp_path / "external")},
        }
    )
    for rank in (0, 1, 2):
        with create_probe(settings, run_id="run", rank=rank) as probe:
            for iteration in range(4):
                with probe.iteration(iteration), probe.stage("step"), probe.stage("nested{stage}"):
                    pass
        expected = []
        if rank != 2:
            for count, iteration in enumerate((1, 3), start=1):
                label = f"kirl/run/train/rank-{rank}/iteration-{iteration}-capture-{count}"
                ranges = [label, "step", "nested{stage}", "pop", "pop", "pop"]
                expected.extend(["start", *ranges, "stop"] if rank == 1 else ranges)
        assert cuda_calls == expected
        cuda_calls.clear()
    report = build_report(tmp_path)
    assert len(report.sessions) == 2
    assert len(report.artifacts) == 4
    assert all(item["status"] == "pending" and item["format"] == "nsys_report_directory" for item in report.artifacts)
    assert not (tmp_path / "external").exists()


def test_external_control_and_disabled_modes(tmp_path, cuda_calls):
    for mode in ("off", "basic", "sampled", "trace"):
        settings = ProfilerSettings(
            global_config=ProfilerConfig(mode=mode, trace_iterations=(0,), output_dir=str(tmp_path)),
            nsight=NsightProfilerConfig(enabled=True, capture_rank=None),
        )
        with create_probe(settings, run_id=mode) as probe, probe.iteration(0), probe.stage("work"):
            pass
    assert cuda_calls == ["kirl/trace/train/rank-0/iteration-0-capture-1", "work", "pop", "pop"]
    assert not build_report(tmp_path).artifacts


def test_start_and_stop_failure_leave_capture_reusable(tmp_path, cuda_calls, monkeypatch):
    import torch

    def fail(*args):
        raise RuntimeError("collector failure")

    policy = ProfilerConfig(mode="trace", trace_iterations=(0, 1, 2), output_dir=str(tmp_path))
    with create_probe(policy, run_id="test", adapters=[NsightProfilerAdapter()]) as probe:
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.nvtx, "range_push", fail)
            with pytest.warns(RuntimeWarning, match="start_capture"), probe.iteration(0):
                cuda_calls.append("ran")
        assert cuda_calls == ["start", "stop", "ran"]
        with monkeypatch.context() as patch:
            patch.setattr(torch.cuda.profiler, "stop", fail)
            with (
                pytest.warns(RuntimeWarning, match="stop_capture"),
                pytest.raises(ValueError, match="training"),
                probe.iteration(1),
                probe.stage("work"),
            ):
                raise ValueError("training")
        with probe.iteration(2):
            pass
    assert cuda_calls[-4:] == ["start", "kirl/test/train/rank-0/iteration-2-capture-3", "pop", "stop"]
    assert [item["status"] for item in build_report(tmp_path).artifacts] == ["failed", "failed"]


def test_unavailable_cuda_is_reported_without_skipping_work(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    policy = ProfilerConfig(mode="trace", trace_iterations=(0,), output_dir=str(tmp_path))
    with (
        create_probe(policy, run_id="cpu", adapters=[NsightProfilerAdapter()]) as probe,
        pytest.warns(RuntimeWarning, match="requires CUDA"),
        probe.iteration(0),
    ):
        probe.metric("done", 1)
    report = build_report(tmp_path)
    assert report.artifacts[0]["status"] == "failed"
    assert any(metric["name"] == "done" for metric in report.metrics)
