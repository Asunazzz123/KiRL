"""Audit a three-step GSM8K job and print step 3 as JSON. Nsight coverage is checked separately."""

import argparse
import json
import math
import re
from pathlib import Path

STEPS = [1, 2, 3]
PROMPTS = [8, 9, 10, 11]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def third(rows, label):
    steps = [r["step"] for r in rows]
    require(steps == STEPS, f"{label}: expected {STEPS}, found {steps}")
    return rows[-1]


def responses(lengths, rewards):
    require(len(lengths) == len(rewards) == 16, "expected 16 responses with scores")
    require(all(1 <= n <= 128 and int(n) == n for n in lengths), "invalid response length")
    require(all(score in (0, 1) for score in rewards), "expected binary GSM8K scores")
    return {"tokens": int(sum(lengths)), "hits": int(sum(rewards)), "capped": lengths.count(128)}


def kirl(path, algo):
    ranks = []
    recompute = json.loads((path / "config.json").read_text())["algo"].get("recompute_old_log_probs", False)
    for rank in (0, 1):
        # Exclude publication of the initial policy (step 0).
        log = [r for r in read(path / f"audit-rank{rank}.jsonl") if r["step"] > 0]
        events = {}
        for name in ("begin", "samples", "train.optimizer", "weight_sync", "end", "vllm.ipc_bytes"):
            events[name] = third([r for r in log if r["event"] == name], f"rank {rank} {name}")
        check, result = log[-2:]
        require(check["event"] == "check" and check["reference_samples"] > 0, "missing reference check")
        changed = check["changed_global"]
        require(len(changed) == (2 if algo == "ppo" else 1) and min(changed) > 0, "no actor/value parameter changes")
        state = {"round_id": 3, "optimizer_step": 3, "policy_version": 3, "consumed_samples": 48}
        require(result["event"] == "result" and result["state"] == state, "unexpected final counters")
        require(result["worker_version"] == events["end"]["version"] == 4, "missing publication 4")
        sample = events["samples"]
        if recompute:
            require(sample["rollout_logprobs_requested"] is False, "unexpected rollout scores")
            scoring = third([r for r in log if r["event"] == algo + ".old_log_prob"], "old_log_prob")
            require(scoring["seconds"] > 0, "missing old probability computation")
        require(sample["ids"] == PROMPTS[rank * 2 : rank * 2 + 2] and sample["version"] == 2, "wrong prompt or policy")
        require(len(sample["tokens"]) == len(sample["rewards"]) == 8, "expected eight responses per rank")
        require(events["vllm.ipc_bytes"]["value"] > 0, "empty weight publication")
        metrics = third([r for r in log if r["event"] == "metrics" and "loss" in r["metrics"]], "metrics")["metrics"]
        require(metrics["rl/optimizer_step"] == 3 and math.isfinite(metrics["loss"]), "invalid optimizer step or loss")
        events.update({r["event"]: r for r in log if r["step"] == 3 and "seconds" in r})
        ranks.append(events)

    # Match analyze.py's decomposition on the rank that finishes generation last.
    r = max(ranks, key=lambda d: d[algo + ".rollout"]["time"])
    rollout = r[algo + ".rollout"]["seconds"]
    actor = r["train.microstep"]["seconds"] + r["train.optimizer"]["seconds"]
    if algo == "grpo":
        rollout -= r["grpo.reward"]["seconds"]
        actor -= r["grpo.reference_forward"]["seconds"]
    lengths = [n for rank in ranks for n in rank["samples"]["tokens"]]
    rewards = [v for rank in ranks for v in rank["samples"]["rewards"]]
    return {
        **responses(lengths, rewards),
        "begin": min(d["begin"]["time"] for d in ranks),
        "end": max(d["end"]["time"] for d in ranks),
        "seconds": max(d["end"]["seconds"] for d in ranks),
        "rollout_s": rollout,
        "actor_s": actor,
        **({"old_logp_s": r[algo + ".old_log_prob"]["seconds"]} if recompute else {}),
        "publish_s": r["weight_sync"]["seconds"],
        "evidence": {**state, "worker_version": 4, "changed_probes_vs_initial": changed},
    }


def verl(path, algo):
    m = third(read(path / "metrics.jsonl"), "metrics")["data"]
    require(m["training/global_step"] == 3 and m["bench/prompt_start"] == 8, "unexpected step or prompts")
    require(
        m["bench/sequences"] == 16 and m["bench/response_tokens"] == m["response_length/mean"] * 16, "batch mismatch"
    )
    updates = re.findall(
        r"VERL_UPDATE (\w+) rank (\d+) step (\d+) param \S+ moment \S+ changed (\d+)",
        (path / "console.log").read_text(),
    )
    evidence = {}
    for role in ["language_model", "value_model"] if algo == "ppo" else ["language_model"]:
        changes = []
        for idx in ("0", "1"):
            events = sorted((int(s), int(n)) for model, rank, s, n in updates if model == role and rank == idx)
            require([s for s, _ in events] == STEPS, f"missing or duplicate update for {role} rank {idx}")
            changes.append(events[-1][1])
        require(sum(changes) > 0, f"no step 3 probe changes for {role}")
        evidence[role + "_changed_by_rank"] = changes
    return {
        "begin": m["bench/start"],
        "end": m["bench/stop"],
        "seconds": m["timing_s/step"],
        "tokens": m["bench/response_tokens"],
        "hits": m["bench/score_sum"],
        "capped": round(m["response_length/clip_ratio"] * 16),
        "rollout_s": m["timing_s/gen"],
        "actor_s": m["timing_s/update_actor"],
        "publish_s": m["timing_s/update_weights"],
        "evidence": evidence,
    }


def slime(path, algo):
    def last(name):
        return third(read(path / (name + ".jsonl")), name)

    s, data, a = last("steps"), last("samples"), last("actor")
    require(sorted(data["groups"]) == [i for i in PROMPTS for _ in range(4)], "prompt group mismatch")
    scored = responses(data["lengths"], data["rewards"])
    if algo == "grpo":
        require(data["versions"] == [["3"]] * 16, "wrong rollout revision")
        require(data["count"] == 16 and data["response_tokens"] == scored["tokens"], "invalid response totals")
        require(a["actor_step"] == 3 and a["optimizer_s"] > 0 and math.isfinite(a["loss"]), "invalid actor update")
        require(a["actor_probes_changed"] > 0 and a["reference_probes_changed"] == 0, "actor/ref probe check failed")
        evidence = {"actor_step": 3, "rollout_version": 3, "changed_probes_vs_initial": a["actor_probes_changed"]}
    else:
        require(last("critic")["critic_update_s"] > 0, "missing critic update")
        updates = read(path / "updates.jsonl")
        require(len(updates) == 6, "expected six optimizer records")
        evidence = {}
        for kind in ("policy_loss", "value_loss"):
            u = third([r for r in updates if r["kind"] == kind], kind)
            require(u["idx"] == 0 and u["batch"] == 16 and math.isfinite(u["grad_norm"]), f"invalid {kind} update")
            evidence[kind + "_grad_norm"] = u["grad_norm"]
    return {
        **scored,
        "begin": s["start"],
        "end": s["stop"],
        "seconds": s["step_s"],
        "rollout_s": s["rollout_s"],
        "actor_s": a["actor_update_s"],
        "publish_s": s["sync_s"],
        "evidence": evidence,
    }


def verify(path):
    require((path / "exit").read_text().strip() == "0", "job did not exit cleanly")
    framework, algo = path.name.split("_")
    require(algo in ("grpo", "ppo"), "unknown algorithm")
    row = {"kirl": kirl, "verl": verl, "slime": slime}[framework](path, algo)
    require(16 <= row["tokens"] <= 2048 and 0 <= row["hits"] <= 16 and 0 <= row["capped"] <= 16, "invalid totals")
    require(row["begin"] < row["end"], "invalid step boundaries")
    for name in ("seconds", "actor_s", "rollout_s", "publish_s"):
        require(math.isfinite(row[name]) and row[name] > 0, f"invalid {name}")
    return {"run": path.name, "step": 3, "prompt_ids": PROMPTS, "sequences": 16, **row, "reward_mean": row["hits"] / 16}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    print(json.dumps(verify(parser.parse_args().run_dir), allow_nan=False))
