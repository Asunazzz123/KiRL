"""Compare PPO windows within each run, including fully online runs without a replay prefix."""

import argparse
import ast
import csv
from itertools import combinations
from pathlib import Path

import numpy as np

MODES = ("joint", "orthogonal", "independent", "reverse")


def load(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def save(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def window(rows, start, end):
    """Row at start is the state before the window. New training batches are (start, end]."""
    pre, post = rows[start], rows[end]
    steps = rows[start + 1 : end + 1]
    change = pre["probe_mse"] - post["probe_mse"]
    bias = post["probe_mean_bias_improvement"] - pre["probe_mean_bias_improvement"]
    spread = (post["probe_ev"] - pre["probe_ev"]) * post["probe_constant_oracle_mse"]
    np.testing.assert_allclose(change, bias + spread, atol=1e-12, rtol=1e-9)
    return {
        "mode": pre["mode"],
        "from_step": start,
        "to_step": end,
        "probe_mse_before": pre["probe_mse"],
        "probe_mse_after": post["probe_mse"],
        "probe_mse_decrease": change,
        "relative_decrease_pct": 100 * change / pre["probe_mse"],
        "bias_contribution": bias,
        "variance_contribution": spread,
        "ev_before": pre["probe_ev"],
        "ev_after": post["probe_ev"],
        "gap_before": pre["probe_separation"],
        "gap_after": post["probe_separation"],
        "mean_after": post["probe_mean"],
        "head_norm_after": post["head_norm"],
        "mean_probe_mse": np.mean([r["probe_mse"] for r in steps]),
        "best_step": int(min(steps, key=lambda r: r["probe_mse"])["step"]),
        "best_mse": min(r["probe_mse"] for r in steps),
        "positive_updates": sum(r["improvement"] > 0 for r in steps),
        "mean_train_mse_decrease": np.mean([r["improvement"] for r in steps]),
        "answers": len(steps) * 16,
        "correct": int(sum(r["correct"] for r in steps)),
        "at_cap": int(sum(r["at_cap"] for r in steps)),
        "train_tokens": int(sum(r["train_tokens"] for r in steps)),
        "peak_allocated_gib": max(r["max_rank_peak_allocated_gib"] for r in steps),
    }


def prompt_panel(rows, mode, step):
    prompt = sorted(
        [r for r in rows if r["mode"] == mode and int(r["step"]) == step], key=lambda r: int(r["prompt_id"])
    )
    assert [int(r["prompt_id"]) for r in prompt] == list(range(40, 56))
    return np.array([[float(r["mse"]), int(r["tokens"])] for r in prompt])


def contrast(rows, left, right, pair):
    """Resample prompts jointly across both methods and endpoints, keeping token weights."""
    a, b, c, d = [prompt_panel(rows, m, s) for s in (10, 30) for m in (left, right)]
    assert all(np.array_equal(a[:, 1], p[:, 1]) for p in (b, c, d))
    w = a[:, 1]
    draws = np.random.default_rng(42).integers(0, len(w), size=(10000, len(w)))
    samples = ast.literal_eval(pair["same_train_per_step"])
    assert len(samples) == 30
    result = {"contrast": pair["contrast"], "new_identical_responses": sum(samples[10:])}
    first, last = a[:, 0] - b[:, 0], c[:, 0] - d[:, 0]
    for key, gap in [("step10", first), ("step30", last), ("change", last - first)]:
        avg = np.average(gap, weights=w)
        values = (gap * w)[draws].sum(1) / w[draws].sum(1)
        result.update(
            {
                f"{key}_gap": avg,
                f"{key}_lo": np.quantile(values, 0.025),
                f"{key}_hi": np.quantile(values, 0.975),
                f"{key}_left_lower": int((gap < 0).sum()),
                f"{key}_right_lower": int((gap > 0).sum()),
            }
        )
    np.testing.assert_allclose(result["step30_gap"], float(pair["mse_diff"]), atol=1e-12)
    return result


def summarize(root):
    steps = load(root / "steps.csv")
    prompts = load(root / "prompt-mse.csv")
    pairs = {r["contrast"]: r for r in load(root / "paired.csv")}
    windows = []
    modes = MODES if any(r["mode"] == "reverse" for r in steps) else MODES[:3]
    for mode in modes:
        series = [
            {k: float(v) if k != "mode" and v else v for k, v in row.items()} for row in steps if row["mode"] == mode
        ]
        assert [r["step"] for r in series] == list(range(31))
        windows.extend(window(series, i, j) for i, j in [(0, 10), (10, 20), (20, 30), (10, 30), (25, 30)])
    save(root / "windows.csv", windows)
    contrasts = [contrast(prompts, l, r, pairs[f"{l} minus {r}"]) for l, r in combinations(modes, 2)]
    save(root / "continuation-pairs.csv", contrasts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tables", type=Path)
    summarize(parser.parse_args().tables)
