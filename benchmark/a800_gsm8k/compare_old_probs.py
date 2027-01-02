"""Audit paired KiRL runs, then compare old log probabilities before the first update."""

import argparse
import itertools
import json
import math
import statistics as stat
from pathlib import Path

from analyze import lines, summarize, write


def audit(path, algo, enabled):
    cfg = json.loads((path / "config.json").read_text())
    assert cfg["algo"]["name"] == algo
    if algo == "ppo":
        cfg["algo"].setdefault("critic_backbone", "shared")
        assert cfg["algo"]["critic_backbone"] == "shared"
    assert cfg["algo"].pop("recompute_old_log_probs") is enabled
    # Only the output paths and the old-policy source can differ between arms.
    del cfg["output_dir"], cfg["best_checkpoint_dir"], cfg["profiler"]["global"]["output_dir"]
    rows, stats = summarize(path)
    ratios, clips, first = [], [], []
    steps = list(range(1, 21))
    for rank in range(2):
        events = lines(path / f"audit-rank{rank}.jsonl")
        samples = [e for e in events if e["event"] == "samples"]
        metrics = [e for e in events if e["event"] == "metrics" and "loss" in e["metrics"]]
        assert [e["step"] for e in samples] == [e["step"] for e in metrics] == steps
        for stage, expected in (
            (algo + ".old_log_prob", enabled),
            ("ppo.old_values", algo == "ppo"),
            (algo + ".policy_forward", True),
        ):
            assert [e["step"] for e in events if e["event"] == stage] == (steps if expected else [])
        for sample, metric in zip(samples, metrics, strict=True):
            assert sample["rollout_logprobs_requested"] is not enabled
            assert len(sample["tokens"]) == 8
            assert sum(sample["tokens"]) == len(sample["action_ids"]) == len(sample["old_log_probs"])
            assert all(math.isfinite(v) and v <= 0 for v in sample["old_log_probs"])
            ratios.append(metric["metrics"]["policy/ratio_mean"])
            clips.append(metric["metrics"]["policy/clip_fraction"])
        first.append(samples[0])
    assert all(map(math.isfinite, ratios + clips))
    for row, ratio, clip in zip(rows, ratios[:20], clips[:20], strict=True):
        row.update(ratio_mean=ratio, clip_fraction=clip)
    assert ratios[:20] == ratios[20:] and clips[:20] == clips[20:]  # metrics are reduced across ranks
    stats.update(ratio_first=ratios[0], ratio_min=min(ratios), ratio_max=max(ratios), clip_max=max(clips))
    return cfg, rows, stats, first


def matched_prefixes(off, on):
    """Same prompt, sample position and causal prefix. Subsequent optimizer steps may have different weights."""
    diffs = []
    identical = 0
    for a, b in zip(off, on, strict=True):
        assert a["ids"] == b["ids"] and a["version"] == b["version"] == 0
        i = j = 0
        for left, right in zip(map(int, a["tokens"]), map(int, b["tokens"]), strict=True):
            for k in range(min(left, right)):
                if a["action_ids"][i + k] != b["action_ids"][j + k]:
                    break
                diffs.append(abs(a["old_log_probs"][i + k] - b["old_log_probs"][j + k]))
            else:
                identical += int(left == right)
            i += left
            j += right
    # Only when the entire first batch matches can we reconstruct the off-arm
    # training ratio. KiRL logs the mean of two per-rank token means.
    ratio = None
    if identical == 16:
        ratio = stat.mean(
            stat.mean(math.exp(y - x) for x, y in zip(a["old_log_probs"], b["old_log_probs"], strict=True))
            for a, b in zip(off, on, strict=True)
        )
    return {
        "step1_identical_responses": identical,
        "step1_matched_tokens": len(diffs),
        "step1_reconstructed_off_ratio": ratio,
        "logp_abs_mean": stat.mean(diffs) if diffs else None,
        "logp_abs_p95": stat.quantiles(diffs, n=100, method="inclusive")[94] if len(diffs) > 1 else None,
        "logp_abs_max": max(diffs, default=None),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default=Path("artifacts/a800-oldprob-20270101"), type=Path)
    parser.add_argument("--out", default=Path("docs/asset/a800-oldprob"), type=Path)
    parser.add_argument("--algo", choices=["grpo", "ppo"], nargs="+", default=["grpo", "ppo"])
    args = parser.parse_args()
    summary, steps, pairs, intervals = [], [], [], []
    for algo in args.algo:
        configs, first, stats, warm = {}, {}, {}, {}
        for mode in ("off", "on"):
            path = args.raw / mode / f"kirl_{algo}"
            configs[mode], rows, stats[mode], first[mode] = audit(path, algo, mode == "on")
            warm[mode] = [r["seconds"] for r in rows[1:]]
            intervals.append(tuple(float((path / name).read_text()) for name in ("start", "stop")))
            steps.extend({"mode": mode, **row} for row in rows)
            summary.append({"mode": mode, **stats[mode]})
        assert configs["off"] == configs["on"]
        a, b = stats["off"], stats["on"]
        matched = matched_prefixes(first["off"], first["on"])
        if matched["step1_reconstructed_off_ratio"] is not None:
            assert math.isclose(matched["step1_reconstructed_off_ratio"], a["ratio_first"], rel_tol=1e-6)
        pairs.append(
            {
                "algo": algo,
                "step_pct": 100 * (b["mean_s"] / a["mean_s"] - 1),
                "tok_s_pct": 100 * (b["tok_s"] / a["tok_s"] - 1),
                "slower_steps": sum(y > x for x, y in zip(warm["off"], warm["on"], strict=True)),
                **{
                    f"delta_{k}": b.get(k, 0) - a.get(k, 0)
                    for k in ("mean_s", "rollout", "old_logp", "values", "ref", "actor", "publish", "warm_tokens")
                },
                **matched,
            }
        )
    intervals.sort()
    assert all(t1 <= t2 for (_, t1), (t2, _) in itertools.pairwise(intervals))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("steps", steps), ("summary", summary), ("delta", pairs)):
        write(args.out / f"{name}.tsv", rows)
    print((args.out / "delta.tsv").read_text())


if __name__ == "__main__":
    main()
