"""Audit an earlier run against the recorded replay prefix, one row per rank and step.

Trajectory, fixed-target and counter mismatches fail the command. Numeric drift
is reported without applying a tolerance. Global metrics appear on rank 0 only.
This compares recorded observations, not unrecorded optimizer or model tensors.
"""

import argparse
import csv
import json
import math
from itertools import islice
from pathlib import Path

MODES = ("joint", "orthogonal", "independent")
COUNTERS = ("round_id", "optimizer_step", "policy_version", "consumed_samples")


def prefix(path, n):
    # The extending run may still be writing post-prefix records.
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in islice(f, n)]
    if len(rows) != n:
        raise ValueError(f"{path} contains only {len(rows)} of {n} required records")
    return rows


def compare(row, name, old, new, *, required=False):
    if len(old) != len(new):
        raise ValueError(f"{name} length mismatch at {row['mode']} step {row['step']} rank {row['rank']}")
    delta = 0.0
    for a, b in zip(old, new, strict=True):
        if a is None and b is None:  # The first step has no defined critic gradient cosine.
            continue
        if a is None or b is None or not math.isfinite(a) or not math.isfinite(b):
            raise ValueError(f"Undefined or non-finite {name} at {row['mode']} step {row['step']}")
        delta = max(delta, abs(a - b))
    row[name + "_max_abs"] = delta
    row[name + "_exact"] = old == new
    row["max_abs"] = max(row["max_abs"], delta)
    row["trajectory_exact" if required else "numeric_exact"] &= old == new
    row["exact"] &= old == new


def compare_fields(row, name, a, b):
    if a.keys() != b.keys():
        raise ValueError(f"Different {name} keys: {a.keys() ^ b.keys()}")
    for key in sorted(a):
        compare(row, f"{name}/{key}", [a[key]], [b[key]], required=key.startswith("rl/"))
    row[name + "_max_abs"] = max((row[f"{name}/{k}_max_abs"] for k in a), default=0.0)
    row[name + "_exact"] = a == b


def compare_batches(row, name, a, b):
    if len(a) != len(b) or not a:
        raise ValueError(f"Missing or misaligned {name} batches")
    fields = ["ids", "lengths", "scores", "actions", "target", "v"]
    if name == "train":
        fields.append("before")
    for batch in a + b:
        n = sum(batch["lengths"])
        if len(batch["ids"]) != 2 or len(batch["scores"]) != 8 or len(batch["lengths"]) != 8:
            raise ValueError(f"Unexpected {name} prompt or response count")
        if n <= 0 or any(len(batch[k]) != n for k in fields[3:]):
            raise ValueError(f"Misaligned {name} token fields")
    row[name + "_tokens"] = sum(len(batch["actions"]) for batch in a)
    for key in fields:
        old = [v for batch in a for v in batch[key]]
        new = [v for batch in b for v in batch[key]]
        required = key in ("ids", "lengths", "scores", "actions") or (name == "fixed" and key == "target")
        compare(row, f"{name}_{key}", old, new, required=required)


def verify(old, new, mode):
    old, new = old / mode, new / mode
    steps = json.loads((old / "result-0.json").read_text())["global_step"]
    if steps < 1:
        raise ValueError("Expected a nonempty completed reference run")
    metrics = [prefix(path / "metrics.jsonl", steps) for path in (old, new)]
    for rank in (0, 1):
        filename = f"rank-{rank}.jsonl"
        before, after = [prefix(path / filename, steps + 1) for path in (old, new)]
        if json.loads((old / f"result-{rank}.json").read_text())["global_step"] != steps:
            raise ValueError("Reference ranks disagree on step count")
        for step, (a, b) in enumerate(zip(before, after, strict=True)):
            if a["step"] != step or a["rank"] != rank:
                raise ValueError(f"Unexpected reference order at {old / filename} step {step}")
            row = {
                "mode": mode,
                "step": step,
                "rank": rank,
                "trajectory_exact": True,
                "numeric_exact": True,
                "exact": True,
                "max_abs": 0.0,
                "head_elements": len(a["head"]),
            }
            for key in ("step", "rank", "version"):
                compare(row, key, [a[key]], [b[key]], required=True)
            for key in COUNTERS:
                compare(row, key, [a["state"][key]], [b["state"][key]], required=True)
            compare(row, "head", a["head"], b["head"])
            compare_batches(row, "fixed", a["fixed"], b["fixed"])
            if step:
                compare_batches(row, "train", [a["train"]], [b["train"]])
                compare_fields(row, "gradient", a["gradient"], b["gradient"])
                if rank == 0:
                    # End-of-run train_loss/train_runtime aggregates are not step metrics.
                    x, y = [log[step - 1] for log in metrics]
                    if x["step"] != step or y["step"] != step or "value/loss" not in x:
                        raise ValueError(f"Missing training metrics for {mode} step {step}")
                    compare_fields(row, "metrics", x, y)
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old_results", type=Path)
    parser.add_argument("new_results", type=Path)
    parser.add_argument("output_csv", type=Path)
    parser.add_argument("--drift", type=Path, help="Also report token-level prediction drift by mode and step")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    args = parser.parse_args()
    rows = []
    for mode in args.modes:
        group = list(verify(args.old_results, args.new_results, mode))
        rows.extend(group)
        print(
            f"{mode}: exact={sum(r['exact'] for r in group)}/{len(group)}, "
            f"trajectory_exact={all(r['trajectory_exact'] for r in group)}, "
            f"max_abs={max(r['max_abs'] for r in group):.9g}"
        )
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    if not all(r["trajectory_exact"] for r in rows):
        raise SystemExit("Replay trajectory, fixed target or counter mismatch. See the CSV for affected steps.")
    if args.drift:
        import numpy as np

        drift = []
        for mode in args.modes:
            n = sum(r["mode"] == mode and not r["rank"] for r in rows)
            sources = [
                [prefix(root / mode / f"rank-{rank}.jsonl", n) for rank in range(2)]
                for root in (args.old_results, args.new_results)
            ]
            for step in range(n):
                a, b = [
                    np.concatenate([batch["v"] for part in run for batch in part[step]["fixed"]]) for run in sources
                ]
                target = np.concatenate([batch["target"] for part in sources[0] for batch in part[step]["fixed"]])
                old_mse = np.mean((a - target) ** 2)
                new_mse = np.mean((b - target) ** 2)
                drift.append(
                    {
                        "mode": mode,
                        "step": step,
                        "old_mse": old_mse,
                        "replayed_mse": new_mse,
                        "mse_diff": new_mse - old_mse,
                        "v_diff_rms": np.sqrt(np.mean((b - a) ** 2)),
                        "v_diff_max": np.max(np.abs(b - a)),
                        "v_pearson": np.corrcoef(a, b)[0, 1] if a.std() and b.std() else None,
                        "exact_tokens": int((a == b).sum()),
                        "total_tokens": len(a),
                    }
                )
        args.drift.parent.mkdir(parents=True, exist_ok=True)
        with args.drift.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(drift[0]))
            writer.writeheader()
            writer.writerows(drift)


if __name__ == "__main__":
    main()
