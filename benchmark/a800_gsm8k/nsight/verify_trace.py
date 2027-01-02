"""Check a single Nsight Systems export against the training and GPU process logs."""

import argparse
import csv
import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

from verify_steps import require, verify


def csv_rows(path):
    with path.open(newline="") as f:
        return list(csv.reader(f, skipinitialspace=True))[1:]


def mapping(path):
    """deviceId alone can be 0 in both TP=1 subprocesses."""
    devices = {d[2]: int(d[1]) for d in csv_rows(path / "devices.csv")}
    require(set(devices.values()) == {0, 1}, "expected physical GPUs 0 and 1")
    by_pid = defaultdict(Counter)
    names = {}
    for line in csv_rows(path / "processes.csv"):
        if len(line) != 5 or not line[4].isdigit() or line[1] not in devices:
            continue
        _, uid, pid, name, mem = line
        pid = int(pid)
        by_pid[pid][devices[uid]] = max(by_pid[pid][devices[uid]], int(mem))
        if not name.startswith("[") or pid not in names:
            names[pid] = name
    return by_pid, names


def activity(db, markers, rows, bins=480):
    """Union busy intervals on each physical GPU before binning; preserve overlapping categories."""
    bounds = [m for m in markers if m["label"].startswith("bench/")]
    start, stop = min(m["start_ns"] for m in bounds), max(m["end_ns"] for m in bounds)
    gpu_of = {(r["pid"], r["deviceId"]): r["gpu"] for r in rows}
    data = [{key: [0] * bins for key in ("kernel", "nccl", "copy")} for _ in range(2)]
    last = defaultdict(lambda: start)
    duration = stop - start

    def record(gpu, key, a, b):
        a, b = max(a, last[gpu, key]), min(b, stop)
        if b <= a:
            return
        last[gpu, key] = b
        lo, hi = (a - start) * bins, (b - start) * bins
        for i in range(lo // duration, (hi - 1) // duration + 1):
            data[gpu][key][i] += min(hi, (i + 1) * duration) - max(lo, i * duration)

    for pid, dev, a, b, nccl in db.execute("""
        SELECT p.pid,k.deviceId,k.start,k.end,s.value LIKE '%nccl%'
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN PROCESSES p USING(globalPid)
        JOIN StringIds s ON s.id=k.shortName ORDER BY k.start"""):
        gpu = gpu_of[pid, dev]
        record(gpu, "kernel", a, b)
        if nccl:
            record(gpu, "nccl", a, b)
    for pid, dev, a, b in db.execute("""
        SELECT p.pid,m.deviceId,m.start,m.end FROM CUPTI_ACTIVITY_KIND_MEMCPY m
        JOIN PROCESSES p USING(globalPid) ORDER BY m.start"""):
        if (pid, dev) in gpu_of:
            record(gpu_of[pid, dev], "copy", a, b)
    devices = []
    for gpu, tracks in enumerate(data):
        entry = {"gpu": gpu}
        for k, series in tracks.items():
            require(all(0 <= v <= duration for v in series), "invalid interval union")
            entry[k] = [round(100 * n / duration) for n in series]
            entry[k + "_ms"] = round(sum(series) / bins / 1e6, 3)
        devices.append(entry)
    return {"start_ns": start, "end_ns": stop, "bins": bins, "devices": devices}


def read_trace(path, db):
    t = verify(path)
    by_pid, names = mapping(path)
    nvtx = [
        {"pid": pid, "label": label, "start_ns": start, "end_ns": end, "ms": round((end - start) / 1e6, 5)}
        for pid, label, start, end in db.execute("""
        SELECT (globalTid >> 24) & 16777215, text, start, end FROM NVTX_EVENTS
        WHERE (text='GSM8K_CAPTURE' OR text LIKE 'bench/%' OR text LIKE 'stage/%' OR text LIKE 'worker/%')
        AND end IS NOT NULL AND start IS NOT NULL ORDER BY start""")
    ]
    ranges = [x for x in nvtx if x["label"] == "GSM8K_CAPTURE"]
    require(len(ranges) == 1, f"expected one capture, got {len(ranges)}")
    start, end = ranges[0]["start_ns"], ranges[0]["end_ns"]
    require(abs((end - start) / 1e9 - t["seconds"]) < max(1, t["seconds"] * 0.1), "step duration mismatch")
    stages = {x["label"] for x in nvtx}
    require(any(s.startswith("bench/") and "/step3" in s for s in stages), "missing step3")
    framework, algo = path.name.split("_")
    necessary = {
        "kirl": [algo + ".rollout", "train.microstep", "train.optimizer", "weight_sync"],
        "verl": ["gen", "update_actor", "update_weights"],
        "slime": ["rollout", "train", "publish"],
    }[framework]
    if framework == "verl" and algo == "ppo":
        necessary.extend(["values", "update_critic"])
    if framework == "kirl" and t.get("old_logp_s") is not None:
        scoring = [x["pid"] for x in nvtx if x["label"] == f"stage/{algo}.old_log_prob"]
        require(len(scoring) == len(set(scoring)) == 2, "expected one actor scoring range per rank")
        for pid in scoring:
            events = [x for x in nvtx if x["pid"] == pid]
            calls = [x for x in events if x["label"].startswith("stage/actor/")]
            require([x["label"] for x in calls] == ["stage/actor/no_grad", "stage/actor/grad"], "wrong actor calls")
            for call, name in zip(
                calls, ("old_values" if algo == "ppo" else "old_log_prob", "policy_forward"), strict=True
            ):
                parents = [x for x in events if x["label"] == f"stage/{algo}.{name}"]
                require(len(parents) == 1, f"expected one {name} per rank")
                require(
                    parents[0]["start_ns"] <= call["start_ns"] <= call["end_ns"] <= parents[0]["end_ns"],
                    f"actor call outside {name}",
                )
    for stage in necessary:
        require("stage/" + stage in stages, "missing stage " + stage)
    rows = []
    for pid, device, count, ms, first, last, nccl_ms in db.execute("""
        SELECT p.pid,k.deviceId,COUNT(*),SUM(k.end-k.start)/1e6,MIN(k.start),MAX(k.end),
        SUM(CASE WHEN s.value LIKE '%nccl%' THEN k.end-k.start ELSE 0 END)/1e6
        FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN PROCESSES p USING(globalPid)
        JOIN StringIds s ON s.id=k.shortName GROUP BY p.pid,k.deviceId ORDER BY p.pid,k.deviceId"""):
        require(pid in by_pid, f"kernel pid {pid} missing from nvidia-smi")
        observed = by_pid[pid]
        gpu = next(iter(observed)) if len(observed) == 1 else device
        require(gpu in observed, f"cannot map {pid} to physical card")
        rows.append(
            {
                "pid": pid,
                "name": names[pid],
                "gpu": gpu,
                "deviceId": device,
                "observed_gpu_max_MiB": dict(observed),
                "kernels": count,
                "kernel_ms_sum": round(ms, 3),
                "nccl_ms_sum": round(nccl_ms, 3),
                "first_ms": round((first - start) / 1e6, 3),
                "last_ms": round((last - start) / 1e6, 3),
            }
        )
    copies = [
        {"pid": pid, "kind": kind, "calls": n, "bytes": size, "ms_sum": round(ms, 3)}
        for pid, kind, n, size, ms in db.execute("""
          SELECT p.pid, e.label, COUNT(*), SUM(m.bytes), SUM(m.end-m.start)/1e6
          FROM CUPTI_ACTIVITY_KIND_MEMCPY m JOIN PROCESSES p USING(globalPid)
          JOIN ENUM_CUDA_MEMCPY_OPER e ON e.id=m.copyKind GROUP BY 1,2 ORDER BY 1,2""")
    ]
    top = [
        {"kernel": name, "calls": n, "ms_sum": round(ms, 3)}
        for name, n, ms in db.execute("""
          SELECT s.value,COUNT(*),SUM(k.end-k.start)/1e6 FROM CUPTI_ACTIVITY_KIND_KERNEL k
          JOIN StringIds s ON s.id=k.shortName GROUP BY s.value ORDER BY 3 DESC LIMIT 20""")
    ]
    diagnostics = [
        {"level": severity, "message": msg, "pids": ids}
        for severity, msg, ids in db.execute("""
          SELECT severity,text,GROUP_CONCAT(p.pid) FROM DIAGNOSTIC_EVENT e
          LEFT JOIN PROCESSES p USING(globalPid) WHERE severity IN (2,3) GROUP BY 1,2""")
    ]
    api = db.execute("SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_RUNTIME").fetchone()[0]
    rep = path / (path.name + ".nsys-rep")
    with rep.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    return {
        "step": t,
        "bytes": rep.stat().st_size,
        "sha256": sha,
        "nvtx": nvtx,
        "processes": rows,
        "kernel_count": sum(r["kernels"] for r in rows),
        "cuda_api_count": api,
        "copies": copies,
        "top_kernels": top,
        "diagnostics": diagnostics,
        "timeline": activity(db, nvtx, rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    path = parser.parse_args().path.resolve()
    with sqlite3.connect((path / "trace.sqlite").as_uri() + "?mode=ro", uri=True) as db:
        info = read_trace(path, db)
    (path / "verification.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    for row in info["processes"]:
        print(row["pid"], row["name"], row["gpu"], row["kernels"], row["first_ms"], row["last_ms"])
    for gpu in (0, 1):
        pids = {r["pid"] for r in info["processes"] if r["gpu"] == gpu and r["kernels"] > 1000}
        require(len(pids) >= (3 if path.name == "slime_ppo" else 2), f"gpu{gpu}: missing GPU workers")
    print("Verified", path.name, info["kernel_count"], "kernels", info["cuda_api_count"], "CUDA APIs", info["sha256"])


if __name__ == "__main__":
    main()
