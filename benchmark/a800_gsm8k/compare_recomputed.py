"""Compare training-side old-policy scoring using original 20-step logs and optional Nsight exports."""

import argparse
import hashlib
import json
import math
import sqlite3
import statistics as stat
from pathlib import Path

from analyze import lines, summarize, write

DATA = Path("artifacts/a800-gsm8k-20270101")
ON = Path("artifacts/a800-oldprob-20270101")
BATCH = Path("artifacts/a800-verl-logp-20270101")
TRACES = Path("artifacts/a800-gsm8k-nsight-20270101")
RUNS = ("kirl_grpo", "verl_grpo", "slime_grpo", "kirl_ppo", "verl_ppo")
STAGES = ("rollout", "old_logp", "ref", "values", "actor", "critic", "publish")


def stages(r):
    out = {k: r.get(k) or 0 for k in STAGES}
    out["rest"] = (r.get("seconds") or r["mean_s"]) - sum(out.values())
    assert math.isclose(out["rest"], sum(r.get(k) or 0 for k in ("adv", "reward", "other")), abs_tol=1e-6)
    return out


def gap(base, target, series):
    a, b = series[base], series[target]
    assert [r["step"] for r in a] == [r["step"] for r in b] == list(range(1, 21))
    delta = [y["seconds"] - x["seconds"] for x, y in zip(a[1:], b[1:], strict=True)]
    components = {
        k: stat.mean(stages(y)[k] - stages(x)[k] for x, y in zip(a[1:], b[1:], strict=True)) for k in stages(a[0])
    }
    assert math.isclose(sum(components.values()), stat.mean(delta))
    return {
        "baseline": base,
        "target": target,
        "step1_s": b[0]["seconds"] - a[0]["seconds"],
        "mean_delta_s": stat.mean(delta),
        "median_delta_s": stat.median(delta),
        "pct": 100 * stat.mean(delta) / stat.mean(x["seconds"] for x in a[1:]),
        "min_delta_s": min(delta),
        "max_delta_s": max(delta),
        "target_slower": sum(d > 0 for d in delta),
        "exclude_first_5_s": stat.mean(delta[4:]),
        **components,
    }


def trace(name, directory):
    # Group training kernels by process. KiRL GRPO has nested ranges whose synchronization
    # boundaries cross launches, so count log-softmax across the full step without double counting.
    root = (ON / "traces" if name.startswith("kirl") else TRACES) / name
    info = json.loads((root / "verification.json").read_text())
    assert hashlib.sha256((root / (name + ".nsys-rep")).read_bytes()).hexdigest() == info["sha256"]
    db = sqlite3.connect((directory / (name + ".sqlite")).resolve().as_uri() + "?mode=ro", uri=True)
    assert db.execute("SELECT count(*) FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[0] == info["kernel_count"]
    workers = [p for p in info["processes"] if "vllm" not in p["name"].lower() and "sglang" not in p["name"]]
    assert sorted(p["gpu"] for p in workers) == [0, 1]
    for proc in workers:
        pid = proc["pid"]
        kernels = db.execute(
            """
            SELECT s.value, k.gridX, COUNT(*), sum(k.end-k.start)/1e6
            FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN PROCESSES p USING(globalPid)
            JOIN StringIds s ON s.id=k.demangledName
            WHERE p.pid=? AND s.value LIKE '%LogSoftMax%Epilogue%'
            GROUP BY 1,2""",
            (pid,),
        ).fetchall()
        ranges = {
            e["label"]: (e["start_ns"], e["end_ns"]) for e in info["nvtx"] if e["pid"] == pid or name.startswith("verl")
        }
        ref = next(
            ranges[k]
            for k in (
                "stage/ref",
                "stage/grpo.reference_forward",
                "stage/ppo.reference_forward",
                "worker/ref_logprob_s",
            )
            if k in ranges
        )
        h2d, dma = db.execute(
            """
            SELECT sum(bytes), sum(m.end-m.start)/1e6 FROM CUPTI_ACTIVITY_KIND_MEMCPY m
            JOIN PROCESSES p USING(globalPid) WHERE p.pid=? AND m.copyKind=1 AND m.start>=? AND m.start<?""",
            (pid, *ref),
        ).fetchone()
        row = {
            "name": name,
            "gpu": proc["gpu"],
            "pid": pid,
            "response_tokens": info["step"]["tokens"],
            "logsoftmax_grid_x": ",".join(map(str, sorted({k[1] for k in kernels}))),
            "ref_h2d_GiB": (h2d or 0) / 2**30,
            "ref_h2d_ms": dma or 0,
        }
        for kind in ("Forward", "Backward"):
            selected = [k for k in kernels if "LogSoftMax" + kind + "Epilogue" in k[0]]
            assert selected
            row[kind.lower() + "_calls"] = sum(k[2] for k in selected)
            row[kind.lower() + "_ms"] = sum(k[3] for k in selected)
        if name.startswith("verl"):
            log = lines(root / "metrics.jsonl")[-1]["data"]
            row["all_tokens"] = log["perf/total_num_tokens"]
            assert row["forward_calls"] == 3 * row["backward_calls"]
            for stage, api in (
                ("old_log_prob", "cuMemSetAccess"),
                ("update_weights", "cuMemUnmap"),
                ("update_weights", "cuMemRelease"),
            ):
                count, elapsed = db.execute(
                    """
                    SELECT COUNT(*),sum(a.end-a.start)/1e6 FROM CUPTI_ACTIVITY_KIND_RUNTIME a
                    JOIN StringIds s ON s.id=a.nameId WHERE ((a.globalTid >> 24) & 16777215)=?
                    AND a.start>=? AND a.start<? AND s.value=?""",
                    (pid, *ranges["stage/" + stage], api),
                ).fetchone()
                row[api + "_calls"], row[api + "_ms"] = count, elapsed
        yield row
    db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("docs/asset/a800-verl-logp"))
    parser.add_argument("--sqlite-dir", type=Path, help="nsys export files named <framework>_<algorithm>.sqlite")
    parser.add_argument("--baseline-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    series, stats = {}, []
    pairs = [("kirl_grpo", "verl_grpo"), ("slime_grpo", "verl_grpo"), ("kirl_ppo", "verl_ppo")]
    paths = {n: (ON / "on" if n.startswith("kirl") else DATA / "runs") / n for n in RUNS}
    if not args.baseline_only:
        paths["batched_grpo"] = BATCH / "runs/verl_grpo"
        pairs.extend([("verl_grpo", "batched_grpo"), ("kirl_grpo", "batched_grpo")])
    for n, p in paths.items():
        rows, s = summarize(p)
        if n.startswith("kirl"):
            assert json.loads((p / "config.json").read_text())["algo"]["recompute_old_log_probs"] is True
            assert all(r["old_logp"] > 0 for r in rows)
        series[n] = rows
        stats.append(
            {
                "name": n,
                "mean_s": s["mean_s"],
                "first_s": s["first_s"],
                "all_mean_s": s["all_step_s"] / 20,
                "warm_tokens": s["warm_tokens"],
                "tok_s": s["tok_s"],
                "peak_GiB": max(s["peak0_GiB"], s["peak1_GiB"]),
                **stages(s),
                "longest_request_s": s.get("generate_max"),
            }
        )
    write(args.out / "summary.tsv", stats)
    write(args.out / "deltas.tsv", [gap(x, y, series) for x, y in pairs])
    write(
        args.out / "steps.tsv",
        [
            {"name": n, "step": r["step"], "seconds": r["seconds"], "tokens": r["tokens"], **stages(r)}
            for n, rows in series.items()
            for r in rows
        ],
    )
    if args.sqlite_dir:
        details = [r for n in RUNS for r in trace(n, args.sqlite_dir)]
        for n in ("verl_grpo", "verl_ppo"):
            pair = [r for r in details if r["name"] == n]
            assert sum(r["backward_calls"] for r in pair) == pair[0]["all_tokens"]
        write(args.out / "trace.tsv", details)


if __name__ == "__main__":
    main()
