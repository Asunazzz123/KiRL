"""Compare 20-step KiRL and slime PPO runs from one benchmark directory.

Use --raw DIR containing runs/{kirl_ppo,slime_ppo}. Only rows with additive=1
in breakdown.csv enter the step total. Durations are seconds. Throughput uses
generated response tokens divided by the sum of measured step durations.
"""

import argparse
import csv
import json
import math
import statistics as stat
from datetime import datetime, timedelta, timezone
from pathlib import Path

from analyze import lines, summarize

STEPS = list(range(1, 21))


def check_inputs(runs):
    """Reject legacy shared-backbone jobs and stale or concatenated worker logs."""
    kirl = runs / "kirl_ppo"
    cfg = json.loads((kirl / "config.json").read_text())
    algo = cfg["algo"]
    if (
        cfg.get("controller_mode") != "managed"
        or algo.get("critic_backbone") != "independent"
        or algo.get("recompute_old_log_probs") is not True
        or algo["name"] != "ppo"
    ):
        raise ValueError(f"{kirl}: expected managed PPO with an independent critic and actor recomputation")
    for rank in range(2):
        events = lines(kirl / f"audit-rank{rank}.jsonl")
        (check,) = [e for e in events if e["event"] == "check"]
        assert check["components"] == ["actor", "value_head", "critic"] and len(check["changed_global"]) == 3
        for name in ("samples", "ppo.old_values", "ppo.old_log_prob"):
            assert [e["step"] for e in events if e["event"] == name] == STEPS
        for e in events:
            if e["event"] == "samples":
                assert e["rollout_logprobs_requested"] is False
                assert len(e["tokens"]) == len(e["rewards"]) == 8
                assert len(e["old_log_probs"]) == len(e["action_ids"]) == sum(e["tokens"])
                assert all(math.isfinite(x) and x <= 0 for x in e["old_log_probs"])
    slime = runs / "slime_ppo"
    for name in ("steps", "actor", "critic", "samples"):
        records = lines(slime / f"{name}.jsonl")
        assert [r["step"] for r in records] == STEPS, f"Unexpected {name} step sequence in {slime}"
        if name == "samples":
            for r in records:
                assert len(r["lengths"]) == len(r["rewards"]) == 16 and all(1 <= n <= 128 for n in r["lengths"])


def gpu_samples(path, rows):
    """Retain per-device step samples. analyze.summarize also checks whole-process peaks."""
    devices = [[], []]
    tz = timezone(timedelta(hours=8))
    with (path / "gpu.csv").open() as f:
        reader = csv.reader(f)
        next(reader)
        for fields in reader:
            if len(fields) == 5:
                stamp, index, util, mib, _ = fields
                ts = datetime.strptime(stamp, "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=tz).timestamp()
                devices[int(index)].append((ts, int(util), int(mib) / 1024))
    for row in rows:
        for i, samples in enumerate(devices):
            selected = [s for s in samples if row["begin"] <= s[0] < row["end"]]
            assert selected, f"No GPU {i} samples for {path}, step {row['step']}"
            row[f"gpu{i}_samples"] = len(selected)
            row[f"gpu{i}_util_pct"] = stat.mean(s[1] for s in selected)
            row[f"peak{i}_GiB"] = max(s[2] for s in selected)
        row["gpu_util_pct"] = stat.mean([row["gpu0_util_pct"], row["gpu1_util_pct"]])


def describe(rows, process):
    times = [r["seconds"] for r in rows]
    seconds = sum(times)
    span = rows[-1]["end"] - rows[0]["begin"]
    tokens = sum(r["tokens"] for r in rows)
    responses = sum(r["responses"] for r in rows)
    stats = {
        "framework": rows[0]["framework"],
        "window": f"{rows[0]['step']}-{rows[-1]['step']}",
        "steps": len(rows),
        "begin": rows[0]["begin"],
        "end": rows[-1]["end"],
        "total_step_s": seconds,
        "mean_s": stat.mean(times),
        "median_s": stat.median(times),
        "p90_s": stat.quantiles(times, n=10, method="inclusive")[8],
        "responses": responses,
        "tokens": tokens,
        "tok_s": tokens / seconds,
        "responses_s": responses / seconds,
        "tokens_per_response": tokens / responses,
        "cycle_s": span / len(rows),
        "cycle_tok_s": tokens / span,
        "hits": sum(r["hits"] for r in rows),
        "capped": sum(r["capped"] for r in rows),
    }
    for i in range(2):
        stats[f"peak{i}_GiB"] = max(r[f"peak{i}_GiB"] for r in rows)
        n = sum(r[f"gpu{i}_samples"] for r in rows)
        stats[f"gpu{i}_samples"] = n
        stats[f"gpu{i}_util_pct"] = sum(r[f"gpu{i}_util_pct"] * r[f"gpu{i}_samples"] for r in rows) / n
    stats["gpu_util_pct"] = stat.mean([stats["gpu0_util_pct"], stats["gpu1_util_pct"]])
    if rows[0]["step"] == 1:
        stats.update(
            first_s=times[0],
            startup_s=process["startup_s"],
            process_s=process["process_s"],
            process_peak0_GiB=process["peak0_GiB"],
            process_peak1_GiB=process["peak1_GiB"],
        )
    return stats


def stages(r):
    """Map native timers to non-overlapping categories and retain diagnostic detail."""
    # KiRL's values timer includes both no-grad forwards, old_logp extracts action scores.
    # Its actor timer is train.microstep (including policy_forward) plus train.optimizer.
    # slime reports separate updates. Sleep/wake timers have 0.1 s resolution.
    parts = {
        "rollout_and_reward": r["rollout"] + r.get("reward", 0),
        "old_policy_and_values": r["values"] + r["old_logp"],
        "reference": r["ref"],
        "actor_and_critic_update": r["actor"] + r.get("critic", 0),
        "train_sleep_wake": r.get("residency_s", 0),
        "engine_swap": r.get("swap", 0),
        "publish": r["publish"],
        "advantages_and_other": r["other"] + r.get("adv", 0),
    }
    assert math.isclose(sum(parts.values()), r["seconds"], abs_tol=1e-6)
    if r["framework"] == "kirl":
        detail = {
            "rollout": r["rollout"],
            "reward": r["reward"],
            "actor_critic_no_grad": r["values"],
            "extract_old_logp": r["old_logp"],
            "advantages": r["adv"],
            "train_microstep": r["actor"] - r["optimizer"],
            "policy_forward_nested": r["forward"],
            "optimizer": r["optimizer"],
        }
    else:
        detail = {
            "critic_values": r["values"],
            "actor_old_logp": r["old_logp"],
            "actor_update": r["actor"],
            "critic_update": r["critic"],
            "actor_wake_up": r["actor_wake_up"],
            "actor_sleep": r["actor_sleep"],
            "critic_wake_up": r["critic_wake_up"],
            "critic_sleep": r["critic_sleep"],
            "train_total_inclusive": r["train_total"],
        }
    return parts, detail


def breakdown(rows, stats):
    timers = [stages(r) for r in rows]
    for index, fields in enumerate(timers[0]):
        for name in fields:
            mean = stat.mean(t[index][name] for t in timers)
            yield {
                "framework": stats["framework"],
                "window": stats["window"],
                "stage": name,
                "additive": int(index == 0),
                "mean_s": mean,
                "share_pct": 100 * mean / stats["mean_s"],
            }


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def compare(kirl, slime, duration):
    for row in (kirl, slime):
        row["slime_over_kirl_step_ratio"] = slime[duration] / kirl[duration]
        row["kirl_over_slime_tok_ratio"] = kirl["tok_s"] / slime["tok_s"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    runs = args.raw / "runs"
    check_inputs(runs)
    series, processes, intervals = [], [], []
    for name in ("kirl_ppo", "slime_ppo"):
        path = runs / name
        rows, process = summarize(path)
        start, stop = (float((path / f).read_text()) for f in ("start", "stop"))
        assert all(start <= r["begin"] < r["end"] <= stop for r in rows)
        intervals.append((start, stop))
        gpu_samples(path, rows)
        for r in rows:
            r["responses"] = 16  # Both readers verify four prompts with four responses per step.
            r["responses_s"] = r["responses"] / r["seconds"]
        series.append(rows)
        processes.append(process)
    first, last = sorted(intervals)
    assert first[1] <= last[0], "Benchmark processes overlapped"
    for kirl, slime in zip(*series, strict=True):
        compare(kirl, slime, "seconds")
    summaries, parts = [], []
    for offset in (0, 1):
        pair = []
        for rows, process in zip(series, processes, strict=True):
            stats = describe(rows[offset:], process)
            pair.append(stats)
            parts.extend(breakdown(rows[offset:], stats))
        compare(*pair, "mean_s")
        summaries.extend(pair)
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "steps.csv", series[0] + series[1])
    write(args.out / "summary.csv", summaries)
    write(args.out / "breakdown.csv", parts)


if __name__ == "__main__":
    main()
