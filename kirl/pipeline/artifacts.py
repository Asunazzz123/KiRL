"""Paths and offline reports shared by every task runner."""

import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

from ..profiler import build_report


def write_json(path, value):
    path = Path(path)
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
    Path(stream.name).replace(path)


@dataclass(frozen=True)
class StagePaths:
    checkpoints: Path
    models: Path
    profile: Path
    metrics: Path
    logs: Path

    @classmethod
    def resolve(cls, run, stage, roots):
        paths = {}
        for name in cls.__dataclass_fields__:
            if name in roots:
                root = Path(roots[name]).expanduser()
                paths[name] = root / run.parent.name / run.name / stage / name
            else:
                paths[name] = run / "stages" / stage / name
        return cls(**paths)


def build_run_report(run_dir):
    run = Path(run_dir)
    manifest = json.loads((run / "manifest.json").read_text())
    reports = run / "reports"
    reports.mkdir(exist_ok=True)
    stages = {}
    for name, stage in manifest["stages"].items():
        metrics = run / stage["paths"]["metrics"] / "history.jsonl"
        stages[name] = {
            **stage,
            "history": [json.loads(line) for line in metrics.read_text().splitlines()] if metrics.exists() else [],
        }
        build_report(sorted((run / stage["paths"]["profile"]).rglob("records.jsonl"))).export(
            reports / f"{name}-profile.json"
        )
    write_json(reports / "results.json", {"run_id": run.name, "stages": stages})
    return reports / "results.json"
