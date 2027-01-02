"""Compare held-out Critic separation from the two per-rank logs in each mode.

probe_separation weights valid tokens. within_prompt_gap first averages the
tokens of each answer, then contrasts positive and zero-reward answers per
prompt, then averages the mixed prompts equally. The paired intervals resample
prompts, keeping all answers and all methods together. They are pointwise.
"""

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np

MODES = ("joint", "orthogonal", "independent", "reverse")


def write_csv(path, records):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def panel(pair, reference):
    fixed = sorted((b for r in pair for b in r["fixed"]), key=lambda b: b["ids"][0])
    if [i for b in fixed for i in b["ids"]] != list(range(40, 56)):
        raise ValueError("Expected the original held-out prompt IDs 40–55")
    signature = [{k: b[k] for k in ("ids", "lengths", "actions", "scores", "target")} for b in fixed]
    if not reference:
        reference.extend(signature)
    if reference != signature:
        raise ValueError("Held-out trajectories, rewards or frozen targets changed")

    def vector(key, dtype=np.float64):
        return np.asarray([x for b in fixed for x in b[key]], dtype=dtype)

    lengths = vector("lengths", np.int64)
    scores = vector("scores")
    v = vector("v")
    if len(lengths) != 64 or len(scores) != 64 or set(scores) != {0, 1} or np.any(lengths <= 0):
        raise ValueError("Expected four nonempty, binary-scored answers per prompt")
    for b in fixed:
        if len(b["scores"]) != 4 * len(b["ids"]) or len(b["lengths"]) != len(b["scores"]):
            raise ValueError("Unexpected number of answers")
        if any(len(b[key]) != sum(b["lengths"]) for key in ("v", "target", "actions")):
            raise ValueError("Token and value vectors do not align")
    # The scalar-output linear head has one row. FSDP2 puts both weight
    # and bias on one rank, in parameter order, and the other shard is empty.
    shards = [r["head"] for r in pair if r["head"]]
    if len(shards) != 1 or len(shards[0]) != 2561:
        raise ValueError("Expected a full 2560-component weight vector followed by one bias")
    head = np.asarray(shards[0], dtype=np.float64)
    if not np.isfinite(v).all() or not np.isfinite(head).all():
        raise ValueError("Non-finite value prediction or head parameter")
    return v, lengths, scores, np.linalg.norm(head[:-1])


def measure(mode, step, pair, reference):
    v, lengths, scores, weight_norm = panel(pair, reference)
    positive = np.repeat(scores, lengths) == 1
    pos_mean, neg_mean, std = v[positive].mean(), v[~positive].mean(), v.std()
    gap = pos_mean - neg_mean
    answers = np.array([part.mean() for part in np.split(v, lengths.cumsum()[:-1])]).reshape(-1, 4)
    prompts = []
    for pid, (values, rewards) in enumerate(zip(answers, scores.reshape(-1, 4), strict=True), start=40):
        pos, neg = values[rewards == 1], values[rewards == 0]
        if not len(pos) or not len(neg):
            continue
        delta = pos[:, None] - neg[None, :]
        prompts.append(
            {
                "mode": mode,
                "step": step,
                "prompt_id": pid,
                "positive_answers": len(pos),
                "negative_answers": len(neg),
                "positive_mean": pos.mean(),
                "negative_mean": neg.mean(),
                "gap": pos.mean() - neg.mean(),
                "pairs": delta.size,
                "wins": int((delta > 0).sum()),
                "ties": int((delta == 0).sum()),
                "losses": int((delta < 0).sum()),
            }
        )
    counts = {key: sum(r[key] for r in prompts) for key in ("pairs", "wins", "ties", "losses")}
    if len(prompts) != 12 or counts["pairs"] != 41:
        raise ValueError("Expected 12 mixed-reward prompts and 41 within-prompt pairs")
    mixed = np.mean([r["gap"] for r in prompts])
    return {
        "mode": mode,
        "step": step,
        "probe_pos_mean": pos_mean,
        "probe_neg_mean": neg_mean,
        "probe_separation": gap,
        "probe_std": std,
        "standardized_separation": gap / std if std else None,
        "within_prompt_gap": mixed,
        "mixed_prompts": len(prompts),
        **counts,
        "head_weight_norm": weight_norm,
        "separation_per_head_norm": gap / weight_norm if weight_norm else None,
        "within_prompt_per_head_norm": mixed / weight_norm if weight_norm else None,
    }, prompts


def summarize(results, out, modes):
    reference, rows, prompts, gaps = [], [], [], {}
    for mode in modes:
        base = results / mode
        series = []
        with (base / "rank-0.jsonl").open() as one, (base / "rank-1.jsonl").open() as two:
            for step, lines in enumerate(zip(one, two, strict=True)):
                pair = [json.loads(line) for line in lines]
                if any(r["rank"] != rank or r["step"] != step for rank, r in enumerate(pair)):
                    raise ValueError(f"Misaligned logs at {mode} step {step}")
                row, group = measure(mode, step, pair, reference)
                rows.append(row)
                prompts.extend(group)
                series.append([r["gap"] for r in group])
        if len(series) != 31:
            raise ValueError(f"Expected steps 0–30 for {mode}, found {len(series)} records")
        gaps[mode] = np.asarray(series)

    draws = np.random.default_rng(42).integers(0, 12, size=(10000, 12))
    comparisons = []
    for left, right in combinations(modes, 2):
        for step, diff in enumerate(gaps[left] - gaps[right]):
            low, high = np.quantile(diff[draws].mean(axis=1), [0.025, 0.975])
            comparisons.append(
                {
                    "step": step,
                    "contrast": f"{left} minus {right}",
                    "left": left,
                    "right": right,
                    "gap_diff": diff.mean(),
                    "ci025": low,
                    "ci975": high,
                    "left_larger": int((diff > 0).sum()),
                    "tied_prompts": int((diff == 0).sum()),
                    "right_larger": int((diff < 0).sum()),
                }
            )
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "separation.csv", rows)
    write_csv(out / "separation-prompts.csv", prompts)
    write_csv(out / "separation-pairs.csv", comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("outdir", type=Path)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    args = parser.parse_args()
    if len(args.modes) < 2 or len(set(args.modes)) != len(args.modes):
        parser.error("Select at least two distinct modes")
    summarize(args.results, args.outdir, args.modes)
