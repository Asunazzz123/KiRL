"""Audit the raw outputs and write portable TSV tables. Durations are seconds."""

import argparse
import csv
import itertools
import json
import math
import re
import statistics as stat
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

STAGES = ("rollout", "reward", "old_logp", "ref", "values", "adv", "critic", "actor", "publish", "other")


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def read_kirl(path, algo):
    ranks = []
    for rank in range(2):
        stages = defaultdict(dict)
        events = lines(path / f"audit-rank{rank}.jsonl")
        assert events[-1]["event"] == "result"
        assert events[-1]["state"] == {
            "round_id": 20,
            "optimizer_step": 20,
            "policy_version": 20,
            "consumed_samples": 320,
        }
        assert events[-1]["worker_version"] == 21
        check = next(x for x in events if x["event"] == "check")
        assert all(check["changed_global"]) and check["reference_samples"] > 0
        for x in events:
            if x["event"] == "metrics" and "loss" not in x["metrics"]:
                continue
            assert x["event"] not in stages[x["step"]]
            stages[x["step"]][x["event"]] = x
        ranks.append(stages)
    for i in range(1, 21):
        pair = [rank[i] for rank in ranks]
        samples = [r["samples"] for r in pair]
        assert [p for sample in samples for p in sample["ids"]] == list(range(4 * i - 4, 4 * i))
        assert all(r["end"]["version"] == i + 1 and r["samples"]["version"] == i - 1 for r in pair)
        assert all(r["metrics"]["metrics"]["rl/optimizer_step"] == i for r in pair)
        # Choose the rank that finishes generation last. Its downstream collectives
        # have less waiting for the other rank. All component times use that rank.
        r = max(pair, key=lambda d: d[algo + ".rollout"]["time"])
        sec = {k: v["seconds"] for k, v in r.items() if "seconds" in v}
        reward, ref = sec[algo + ".reward"], sec[algo + ".reference_forward"]
        opt = sec["train.optimizer"]
        actor = sec["train.microstep"] + opt - (ref if algo == "grpo" else 0)
        lengths = [n for s in samples for n in s["tokens"]]
        assert len(lengths) == 16 and min(lengths) > 0 and max(lengths) <= 128
        yield {
            "step": i,
            "begin": min(d["begin"]["time"] for d in pair),
            "end": max(d["end"]["time"] for d in pair),
            "seconds": max(d["end"]["seconds"] for d in pair),
            "tokens": int(sum(lengths)),
            "hits": int(sum(sum(s["rewards"]) for s in samples)),
            "capped": lengths.count(128),
            "rollout": sec[algo + ".rollout"] - (reward if algo == "grpo" else 0),
            "reward": reward,
            **({"old_logp": sec[algo + ".old_log_prob"]} if algo + ".old_log_prob" in sec else {}),
            "ref": ref,
            "values": sec.get("ppo.old_values"),
            "adv": sec["advantages"],
            "actor": actor,
            "optimizer": opt,
            "forward": sec[algo + ".policy_forward"],
            "publish": sec["weight_sync"],
            "ipc_bytes": r["vllm.ipc_bytes"]["value"],
            "loss": r["metrics"]["metrics"]["loss"],
        }


def read_verl(path, algo):
    evidence = re.findall(
        r"VERL_UPDATE (\w+) rank (\d+) step (\d+) param (\S+) moment (\S+) changed (\d+)",
        (path / "console.log").read_text(),
    )
    for role in ["language_model", "value_model"] if algo == "ppo" else ["language_model"]:
        for rank in ("0", "1"):
            updates = [(int(s), int(n)) for r, idx, s, _, _, n in evidence if (r, idx) == (role, rank)]
            assert sorted(s for s, _ in updates) == list(range(1, 21)) and sum(n for _, n in updates) > 0
    for item in lines(path / "metrics.jsonl"):
        m = item.get("data", item)
        i = m["training/global_step"]
        assert m["bench/sequences"] == 16
        assert m["bench/prompt_start"] == (i - 1) * 4
        assert m["bench/response_tokens"] == round(m["response_length/mean"] * 16)
        t = {k[9:]: v for k, v in m.items() if k.startswith("timing_s/")}
        yield {
            "step": i,
            "begin": m["bench/start"],
            "end": m["bench/stop"],
            "seconds": t["step"],
            "tokens": m["bench/response_tokens"],
            "hits": int(m["bench/score_sum"]),
            "capped": round(m["response_length/clip_ratio"] * 16),
            "rollout": t["gen"],
            "reward": t.get("reward"),
            "old_logp": t.get("old_log_prob"),
            "ref": t["ref"],
            "values": t.get("values"),
            "adv": t["adv"],
            "critic": t.get("update_critic"),
            "actor": t["update_actor"],
            "publish": t["update_weights"],
            "loss": m.get("actor/pg_loss"),
            "generate_max": t.get("agent_loop/generate_sequences/max"),
            "score_mean": t.get("agent_loop/compute_score/mean"),
            "grad_norm": m["actor/grad_norm"],
            "critic_grad_norm": m.get("critic/grad_norm"),
        }


def megatron_timers(log):
    """Read rank-zero module timers, rounded by slime to 0.1 s.

    The training processes offload once at startup and again after each update.
    Bound each sleep to the matching wake-up to exclude startup and teardown.
    """
    actors = re.findall(r"MegatronTrainRayActor pid=(\d+).*?Timer actor_train start", log)
    assert len(set(actors)) == 1, set(actors)
    out = defaultdict(dict)
    role_steps = defaultdict(int)
    for pid, name, elapsed in re.findall(
        r"MegatronTrainRayActor pid=(\d+).*?Timer (wake_up|sleep) end \(elapsed: ([0-9.]+)s\)", log
    ):
        role = "actor" if pid == actors[0] else "critic"
        if name == "wake_up":
            role_steps[role] += 1
        step = role_steps[role]
        if step:
            key = role + "_" + name
            assert key not in out[step]
            out[step][key] = float(elapsed)
    return out


def read_slime(path, algo):
    logs = {name: {e["step"]: e for e in lines(path / f"{name}.jsonl")} for name in ("steps", "samples", "actor")}
    assert all(sorted(series) == list(range(1, 21)) for series in logs.values())
    if algo == "ppo":
        console = (path / "console.log").read_text()
        timers = megatron_timers(console)
        loss = {int(s) + 1: float(v) for s, v in re.findall(r" - step (\d+): \{'train/loss': ([^,]+),", console)}
        value_loss = {
            int(s) + 1: float(v)
            for s, v in re.findall(r" - critic-step (\d+): \{'train/critic-value_loss': ([^,]+),", console)
        }
        assert len(loss) == len(value_loss) == 20
        assert len(timers) == 20 and all(len(e) == 4 for e in timers.values())
        critic = {e["step"]: e for e in lines(path / "critic.jsonl")}
        updates = lines(path / "updates.jsonl")
        assert len(updates) == 40 and len(critic) == 20
        for step in range(1, 21):
            pair = [u for u in updates if u["step"] == step]
            assert {u["kind"] for u in pair} == {"policy_loss", "value_loss"}
            assert all(math.isfinite(u["grad_norm"]) and u["batch"] == 16 for u in pair)
            for u in pair:
                key = "grad_norm" if u["kind"] == "policy_loss" else "critic_grad_norm"
                logs["actor"][step][key] = u["grad_norm"]
    else:
        adv = {e["step"]: e for e in lines(path / "advantages.jsonl")}
    for i in range(1, 21):
        s, data, a = [log[i] for log in logs.values()]
        lengths = data["lengths"]
        assert len(lengths) == 16 and len(set(data["groups"])) == 4
        assert sorted(data["groups"]) == [4 * (i - 1) + j // 4 for j in range(16)]
        if algo == "grpo":
            assert a["actor_step"] == i and a["reference_probes_changed"] == 0
            assert all(v == [str(i)] for v in data["versions"])
            assert sum(lengths) == data["response_tokens"] and data["count"] == 16
            if i == 20:
                assert a["actor_probes_changed"] > 0
        yield {
            "step": i,
            "begin": s["start"],
            "end": s["stop"],
            "seconds": s["step_s"],
            "tokens": sum(lengths),
            "hits": int(sum(data["rewards"])),
            "capped": lengths.count(128),
            "rollout": s["rollout_s"],
            "old_logp": a.get("old_logprob_s", a.get("logprob_s")),
            "ref": a.get("ref_logprob_s"),
            "actor": a["actor_update_s"],
            "publish": s["sync_s"],
            "train_total": s["train_s"],
            "optimizer": a.get("optimizer_s"),
            "values": critic[i]["values_s"] if algo == "ppo" else None,
            "critic": critic[i]["critic_update_s"] if algo == "ppo" else None,
            "swap": s.get("swap_s"),
            "clear": s.get("clear_s"),
            "reward_cpu_nested": data.get("reward_cpu_s"),
            "adv_nested": adv[i]["normalize_s"] if algo == "grpo" else None,
            "grad_norm": a.get("actor_grad_norm", a.get("grad_norm")),
            "critic_grad_norm": a.get("critic_grad_norm"),
            "loss": a.get("loss") if algo == "grpo" else loss[i],
            "value_loss": value_loss[i] if algo == "ppo" else None,
            **(timers[i] if algo == "ppo" else {}),
        }


def write(path, rows):
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as fd:
        writer = csv.DictWriter(fd, fieldnames=columns, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 7) if isinstance(v, float) else v for k, v in row.items()})


def summarize(path):
    frame, algo = path.name.split("_")
    assert int((path / "exit").read_text()) == 0
    reader = {"kirl": read_kirl, "verl": read_verl, "slime": read_slime}[frame]
    rows = [dict(framework=frame, algo=algo, **r) for r in reader(path, algo)]
    assert [r["step"] for r in rows] == list(range(1, 21))
    for r in rows:
        assert 16 <= r["tokens"] <= 2048 and 0 <= r["hits"] <= 16
        assert abs(r["end"] - r["begin"] - r["seconds"]) < 0.25
        assert all(math.isfinite(v) for v in r.values() if isinstance(v, float))
        r["other"] = r["seconds"] - sum(r.get(k) or 0 for k in STAGES[:-1])
        if frame == "slime" and algo == "ppo":
            # Keep the launcher's engine transitions separate from train-side sleep/wake.
            r["residency_s"] = sum(r[k] for k in ("actor_wake_up", "actor_sleep", "critic_wake_up", "critic_sleep"))
            r["other"] -= r["residency_s"] + r["swap"]
        assert r["other"] >= -0.005, r
        r["tok_s"] = r["tokens"] / r["seconds"]
    warm = rows[1:]
    times = [r["seconds"] for r in warm]
    peaks = [0, 0]
    device_samples = []
    tz = timezone(timedelta(hours=8))
    with (path / "gpu.csv").open() as f:
        for line in list(csv.reader(f))[1:]:
            if len(line) == 5:
                i = int(line[1])
                peaks[i] = max(peaks[i], int(line[3]) / 1024)
                ts = datetime.strptime(line[0], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=tz).timestamp()
                device_samples.append((ts, int(line[2]), int(line[3]) / 1024, float(line[4])))
    assert min(peaks) > 0
    for r in rows:
        selected = [x for x in device_samples if r["begin"] <= x[0] <= r["end"]]
        r["gpu_util_pct"] = stat.mean(x[1] for x in selected)
        r["gpu_peak_GiB"] = max(x[2] for x in selected)
        r["gpu_power_W"] = stat.mean(x[3] for x in selected)
    span = warm[-1]["end"] - warm[0]["begin"]
    stats = {
        "framework": frame,
        "algo": algo,
        "process_s": float((path / "stop").read_text()) - float((path / "start").read_text()),
        "all_step_s": sum(r["seconds"] for r in rows),
        "startup_s": rows[0]["begin"] - float((path / "start").read_text()),
        "cycle_s": span / len(warm),
        "cycle_tok_s": sum(r["tokens"] for r in warm) / span,
        "first_s": rows[0]["seconds"],
        "median_s": stat.median(times),
        "mean_s": stat.mean(times),
        "p90_s": stat.quantiles(times, n=10, method="inclusive")[8],
        "tokens": sum(r["tokens"] for r in rows),
        "warm_tokens": sum(r["tokens"] for r in warm),
        "tok_s": sum(r["tokens"] for r in warm) / sum(times),
        "gen_tok_s": sum(r["tokens"] for r in warm) / sum(r["rollout"] for r in warm),
        "hits": sum(r["hits"] for r in rows),
        "capped": sum(r["capped"] for r in rows),
        "peak0_GiB": peaks[0],
        "peak1_GiB": peaks[1],
        "gpu_util_pct": stat.mean(r["gpu_util_pct"] for r in warm),
        "gpu_power_W": stat.mean(r["gpu_power_W"] for r in warm),
    }
    for k in (
        *STAGES,
        "optimizer",
        "forward",
        "train_total",
        "generate_max",
        "score_mean",
        "swap",
        "clear",
        "reward_cpu_nested",
        "adv_nested",
        "actor_wake_up",
        "actor_sleep",
        "critic_wake_up",
        "critic_sleep",
        "residency_s",
    ):
        if warm[0].get(k) is not None:
            stats[k] = stat.mean(r[k] for r in warm)
    return rows, stats


def paired(rows):
    """Compare the same four questions per step with KiRL as the baseline."""
    for algo, frame in (("grpo", "verl"), ("grpo", "slime"), ("ppo", "verl")):
        groups = [
            [r for r in rows if r["framework"] == name and r["algo"] == algo and r["step"] > 1]
            for name in ("kirl", frame)
        ]
        if not all(groups):
            continue
        a, b = groups
        diff = [y["seconds"] - x["seconds"] for x, y in zip(a, b, strict=True)]
        result = {
            "algo": algo,
            "framework": frame,
            "mean_delta_s": stat.mean(diff),
            "median_delta_s": stat.median(diff),
            "min_delta_s": min(diff),
            "max_delta_s": max(diff),
            "slower_steps": sum(x > 0 for x in diff),
            "delta_exclude_first_five_s": stat.mean(diff[4:]),
            "kirl_saving_pct": 100 * sum(diff) / sum(r["seconds"] for r in b),
            "kirl_throughput_ratio": sum(r["tokens"] for r in a)
            * sum(r["seconds"] for r in b)
            / (sum(r["tokens"] for r in b) * sum(r["seconds"] for r in a)),
        }
        for stage in STAGES:
            result[stage] = stat.mean((y.get(stage) or 0) - (x.get(stage) or 0) for x, y in zip(a, b, strict=True))
        assert math.isclose(sum(result[k] for k in STAGES), stat.mean(diff))
        yield result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=Path("artifacts/a800-gsm8k-20270101/runs"))
    parser.add_argument("--out", type=Path, default=Path("docs/other/a800-gsm8k"))
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows, stats = [], []
    for algo in ("grpo", "ppo"):
        for framework in ("kirl", "verl", "slime"):
            path = args.raw / f"{framework}_{algo}"
            if args.partial and not (path / "exit").exists():
                continue
            records, summary = summarize(path)
            print(path.name, *(f"{k}={v:.3f}" for k, v in summary.items() if isinstance(v, (float, int))))
            rows.extend(records)
            stats.append(summary)
    spans = sorted(
        (
            min(r["begin"] for r in rows if r["framework"] == s["framework"] and r["algo"] == s["algo"]),
            max(r["end"] for r in rows if r["framework"] == s["framework"] and r["algo"] == s["algo"]),
        )
        for s in stats
    )
    assert all(a[1] <= b[0] for a, b in itertools.pairwise(spans)), "Overlapping runs"
    # Megatron PPO is a standalone test. Keep it out of both comparison files.
    if deltas := list(paired(rows)):
        write(args.out / "paired.tsv", deltas)
    for name, records in (("steps", rows), ("summary", stats)):

        def separate(row):
            return (row["framework"], row["algo"]) == ("slime", "ppo")

        write(args.out / f"{name}.tsv", [r for r in records if not separate(r)])
        solo = [r for r in records if separate(r)]
        if solo:
            write(args.out / f"megatron-{name}.tsv", solo)


if __name__ == "__main__":
    main()
