"""Validate all six artifacts and write an index and per-process/per-range CSVs."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from verify_steps import require, verify

GROUPS = ("kirl_grpo", "verl_grpo", "slime_grpo", "kirl_ppo", "verl_ppo", "slime_ppo")


def write(target, rows):
    with target.open("w", encoding="utf-8-sig", newline="") as f:
        output = csv.DictWriter(f, fieldnames=list(rows[0]))
        output.writeheader()
        output.writerows(rows)


def summarize(root):
    summaries, processes, phases, hashes = [], [], [], []
    for name in GROUPS:
        path = root / name
        d = json.loads((path / "verification.json").read_text())
        step = verify(path)
        require(step == d["step"], "log mismatch for " + name)
        with (path / (name + ".nsys-rep")).open("rb") as fp:
            digest = hashlib.file_digest(fp, "sha256").hexdigest()
        require(digest == d["sha256"], "corrupt transfer " + name)
        hashes.append(f"{digest}  {name}/{name}.nsys-rep")
        gpu = d["timeline"]["devices"]
        require(len(gpu) == 2 and all(v["kernel_ms"] > 0 for v in gpu), "both GPUs are required")
        marks = {r["label"] for r in d["nvtx"]}
        if name.startswith("kirl"):
            for rank in (0, 1):
                require(f"bench/kirl/{name[5:]}/step3/rank{rank}" in marks, "missing KiRL rank")
        if name == "slime_ppo":
            for label in ("worker/actor/actor_update_s", "worker/critic/critic_update_s"):
                require(label in marks, "missing " + label)
        require(not any(r["level"] == 3 for r in d["diagnostics"]), "NSYS reported errors in " + name)
        summaries.append(
            {
                "name": name,
                "scope": "standalone" if name == "slime_ppo" else "fsdp2",
                "step": 3,
                "responses": step["sequences"],
                "tokens": step["tokens"],
                "profiled_s": round(step["seconds"], 4),
                "cuda_kernels": d["kernel_count"],
                "cuda_api_events": d["cuda_api_count"],
                "gpu0_kernel_ms": gpu[0]["kernel_ms"],
                "gpu1_kernel_ms": gpu[1]["kernel_ms"],
                "report_bytes": d["bytes"],
                "gpu_processes": len({r["pid"] for r in d["processes"]}),
                "sha256": digest,
            }
        )
        for p in d["processes"]:
            processes.append(
                {
                    "name": name,
                    "pid": p["pid"],
                    "process": p["name"],
                    "physical_gpu": p["gpu"],
                    "process_device_id": p["deviceId"],
                    "kernels": p["kernels"],
                    "kernel_ms_sum": p["kernel_ms_sum"],
                    "nccl_ms_sum": p["nccl_ms_sum"],
                }
            )
        for m in d["nvtx"]:
            offset = (m["start_ns"] - d["timeline"]["start_ns"]) / 1e6
            phases.append(
                {
                    "name": name,
                    "pid": m["pid"],
                    "label": m["label"],
                    "start_ms": round(offset, 5),
                    "duration_ms": m["ms"],
                }
            )
    write(root / "summary.csv", summaries)
    write(root / "gpu-processes.csv", processes)
    write(root / "nvtx-ranges.csv", phases)
    (root / "SHA256SUMS").write_text("\n".join(hashes) + "\n")
    for r in summaries:
        print(r["name"], r["profiled_s"], r["cuda_kernels"], r["gpu_processes"], r["report_bytes"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    summarize(p.parse_args().root)
