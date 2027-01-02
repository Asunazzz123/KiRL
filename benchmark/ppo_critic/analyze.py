"""Aggregate the two disjoint FSDP shards and verify trajectory/target identity on the held-out panel."""

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

MODES = ("joint", "orthogonal", "independent", "reverse")


def read(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def concat(items, name):
    result = np.array([v for item in items for v in item[name]], dtype=np.float64)
    assert np.isfinite(result).all()
    return result


def vectors(items):
    preds = concat(items, "v")
    target = concat(items, "target")
    lengths = concat(items, "lengths").astype(int)
    rewards = concat(items, "scores")
    ids = np.repeat(concat(items, "ids").astype(int), 4)
    labels = np.repeat(rewards, lengths)
    assert ids.size == lengths.size and preds.size == target.size == lengths.sum() == labels.size
    assert (lengths > 0).all() and (lengths <= 128).all() and set(rewards).issubset({0, 1})
    actions = concat(items, "actions").astype(int)
    assert actions.size == preds.size
    seqs = np.split(actions, lengths.cumsum()[:-1])
    return preds, target, labels, np.repeat(ids, lengths), rewards, seqs


def mse(y, pred):
    return float(np.mean((y - pred) ** 2))


def report(data, mode, reference):
    root = data / mode
    ranks = [read(root / f"rank-{r}.jsonl") for r in range(2)]
    cfg = json.loads((root / "config.json").read_text())
    assert cfg["mode"] == mode
    # Runs recorded before this option existed always started from the shared wrapper.
    cfg["config"]["algo"].setdefault("critic_backbone", "shared")
    assert cfg["config"]["algo"]["critic_backbone"] == "shared"
    steps = cfg["config"]["num_steps"]
    logs = [m for m in read(root / "metrics.jsonl") if "value/loss" in m]
    assert steps > 0 and [m["step"] for m in logs] == list(range(1, steps + 1))
    assert len({r["driver"] for rank in ranks for r in rank}) == 1
    assert len({r["pid"] for rank in ranks for r in rank}) == 2
    for rank in (0, 1):
        result = json.loads((root / f"result-{rank}.json").read_text())
        assert len(ranks[rank]) == steps + 1
        assert result["policy_version"] == steps + 1 and result["rl_state"] == ranks[rank][-1]["state"]
        assert result["global_step"] == steps and np.isfinite(result["metrics"]["train_loss"])
    rows, prompts, live, heads, values = [], [], [], [], []
    for step, pair in enumerate(zip(*ranks, strict=True)):
        for i, r in enumerate(pair):
            assert r["step"] == step and r["version"] == step + 1 and r["rank"] == i and r["pid"] != r["driver"]
            assert r["state"] == {
                "round_id": step,
                "policy_version": step,
                "optimizer_step": step,
                "consumed_samples": step * 16,
            }
        head = concat(pair, "head")
        assert head.size == 2561
        fixed = sorted([b for r in pair for b in r["fixed"]], key=lambda b: b["ids"][0])
        signature = [{k: v for k, v in b.items() if k != "v"} for b in fixed]
        if not reference:
            reference.extend(signature)
        assert reference == signature
        v, y, label, ids, scores, seqs = vectors(fixed)
        assert set(ids) == set(range(40, 56)) and len(scores) == 64
        # At step zero the value head and KL penalty are zero, so targets have a closed form.
        expected = np.concatenate(
            [s * (0.99 * 0.95) ** np.arange(len(a) - 1, -1, -1) for s, a in zip(scores, seqs, strict=True)]
        )
        np.testing.assert_allclose(y, expected, rtol=1e-5, atol=1e-7)
        if not step:
            assert not v.any() and not head.any()
        else:
            assert not np.array_equal(head, heads[-1])
        err = (y - v) ** 2
        improved = (y**2).mean() - err.mean()
        mean_term = y.mean() ** 2 - (y - v).mean() ** 2
        np.testing.assert_allclose(improved, mean_term + y.var() - (y - v).var(), atol=1e-12)
        pos = label == 1
        row = {
            "mode": mode,
            "step": step,
            "probe_mse": err.mean(),
            "probe_ev": 1 - (v - y).var() / y.var(),
            "probe_mean": v.mean(),
            "probe_std": v.std(),
            "probe_pos_mean": v[pos].mean(),
            "probe_neg_mean": v[~pos].mean(),
            "probe_separation": v[pos].mean() - v[~pos].mean(),
            "probe_pos_mse": err[pos].mean(),
            "probe_neg_mse": err[~pos].mean(),
            "probe_target_mean": y.mean(),
            "probe_mean_bias_improvement": mean_term,
            "probe_mean_bias_share": mean_term / improved if improved else None,
            "probe_constant_oracle_mse": y.var(),
            "probe_tokens": v.size,
            "probe_positive": int(scores.sum()),
            "head_norm": np.linalg.norm(head),
            "head_step_norm": np.linalg.norm(head - heads[-1]) if step else None,
            "controller_pid": pair[0]["driver"],
            "max_rank_peak_allocated_gib": max(r["peak_allocated_gib"] for r in pair),
        }
        for i in sorted(set(ids)):
            mask = ids == i
            prompts.append(
                {
                    "mode": mode,
                    "step": step,
                    "prompt_id": i,
                    "tokens": int(mask.sum()),
                    "mse": err[mask].mean(),
                    "mean_v": v[mask].mean(),
                }
            )
        heads.append(head)
        values.append(v)
        if step:
            train = [r["train"] for r in pair]
            post, target, _, train_ids, reward, actions = vectors(train)
            # Keep the original 40 training prompts, then skip the frozen panel (IDs 40–55).
            first = 4 * (step - 1) + (16 if step > 10 else 0)
            assert [i for b in train for i in b["ids"]] == list(range(first, first + 4))
            assert set(train_ids) == set(range(first, first + 4)) and len(actions) == 16
            live.extend(actions)
            pre = concat(train, "before")
            m = logs[step - 1]
            assert abs(m["policy/ratio_mean"] - 1.0) < 0.01
            assert m["reward/mean"] == reward.mean()
            assert pair[0]["gradient"] == pair[1]["gradient"]
            np.testing.assert_allclose(
                m["value/loss"],
                np.mean([0.5 * mse(np.array(b["target"]), np.array(b["before"])) for b in train]),
                rtol=1e-4,
                atol=1e-7,
            )
            row.update(
                {
                    "train_mse_pre": mse(pre, target),
                    "train_mse_post": mse(post, target),
                    "improvement": mse(pre, target) - mse(post, target),
                    "delta_v_rms": np.sqrt(mse(pre, post)),
                    "value_loss": m["value/loss"],
                    "reward": reward.mean(),
                    "correct": int(reward.sum()),
                    "policy_ratio": m["policy/ratio_mean"],
                    "target_mean": target.mean(),
                    "train_tokens": post.size,
                    "at_cap": int(sum(len(s) == 128 for s in actions)),
                    "train_mean_pre": pre.mean(),
                    "train_mean_post": post.mean(),
                    **pair[0]["gradient"],
                }
            )
        rows.append(row)
    if mode in ("orthogonal", "reverse"):
        assert rows[1]["norm_v"] == 0
        for row in rows[1:]:
            if row["projected_cos"] is None:
                # A zero gradient (or total removal of a collinear gradient) has no direction.
                assert row["norm_a"] == 0 or row["norm_v"] == 0 or np.isclose(row["removed_frac"], 1.0)
            else:
                assert abs(row["projected_cos"]) < 1e-5
    return rows, prompts, live, heads, values, cfg


def paired_mse(left, right, step):
    """Pointwise intervals, reusing the same prompt draws across steps and contrasts."""
    a, b = left[0][step], right[0][step]
    p, q = [np.array([[r["mse"], r["tokens"]] for r in run[1] if r["step"] == step]) for run in (left, right)]
    assert np.array_equal(p[:, 1], q[:, 1])
    diff = p[:, 0] - q[:, 0]
    np.testing.assert_allclose(np.average(diff, weights=p[:, 1]), a["probe_mse"] - b["probe_mse"], atol=1e-12)
    idx = np.random.default_rng(42).integers(0, len(p), size=(10000, len(p)))
    boot = np.sum((diff * p[:, 1])[idx], axis=1) / np.sum(p[:, 1][idx], axis=1)
    return {
        "contrast": a["mode"] + " minus " + b["mode"],
        "mse_diff": a["probe_mse"] - b["probe_mse"],
        "ci025": np.quantile(boot, 0.025),
        "ci975": np.quantile(boot, 0.975),
        "left_lower_mse_prompts": int((diff < 0).sum()),
    }


def paired(left, right):
    a, b = left[0][-1], right[0][-1]
    same = [np.array_equal(x, y) for x, y in zip(left[2], right[2], strict=True)]
    return {
        **paired_mse(left, right, a["step"]),
        "same_train_sequences": sum(same),
        "same_step1_sequences": sum(same[:16]),
        "same_train_per_step": [sum(same[i : i + 16]) for i in range(0, len(same), 16)],
        "final_probe_v_rms_diff": np.sqrt(mse(left[4][-1], right[4][-1])),
        "final_head_cos": np.dot(left[3][-1], right[3][-1]) / (a["head_norm"] * b["head_norm"]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--modes", nargs="+", choices=MODES)
    args = parser.parse_args()
    modes = args.modes or (MODES if (args.raw / "reverse").is_dir() else MODES[:3])
    args.out.mkdir(parents=True, exist_ok=True)
    ref = []
    runs = [report(args.raw, m, ref) for m in modes]
    keys = (
        "algo",
        "engine",
        "optimizer",
        "batch_size",
        "gradient_accumulation_steps",
        "generation",
        "rollout",
        "num_steps",
        "reward",
        "controller_mode",
        "seed",
    )
    for run in runs:
        assert run[-1]["sha256"] == runs[0][-1]["sha256"]
        assert all(run[-1]["config"][k] == runs[0][-1]["config"][k] for k in keys)
        rows = run[0]
        print(rows[-1])
        print(
            "Training correct",
            sum(r["correct"] for r in rows[1:]),
            "at cap",
            sum(r["at_cap"] for r in rows[1:]),
            "mean step MSE decrease",
            np.mean([r["improvement"] for r in rows[1:]]),
        )
    write_csv(args.out / "steps.csv", [r for run in runs for r in run[0]])
    write_csv(args.out / "prompt-mse.csv", [r for run in runs for r in run[1]])
    comparisons = [paired(p, q) for p, q in itertools.combinations(runs, 2)]
    if comparisons:
        print(comparisons)
        write_csv(args.out / "paired.csv", comparisons)
        by_step = [
            {"step": step, **paired_mse(p, q, step)}
            for p, q in itertools.combinations(runs, 2)
            for step in range(len(p[0]))
        ]
        write_csv(args.out / "paired-steps.csv", by_step)


if __name__ == "__main__":
    main()
