"""Attribute Megatron sleep / wake-up windows to host APIs without double-counting ranks."""

import argparse
import csv
import json
import sqlite3
from collections import defaultdict
from pathlib import Path


def union(intervals):
    total = 0
    last = -1
    for a, b in sorted(intervals):
        total += max(0, b - max(a, last))
        last = max(last, b)
    return total / 1e9


def main(path):
    trace = json.loads((path / "verification.json").read_text())
    devices = {p["pid"]: p["gpu"] for p in trace["processes"]}
    windows = defaultdict(list)
    for m in trace["nvtx"]:
        if m["label"].startswith("worker/") and m["label"].endswith(("/wake_up", "/sleep")):
            windows[m["pid"]].append(m)
    assert len(windows) == 4 and all(len(seq) == 2 for seq in windows.values())
    db = sqlite3.connect((path / "trace.sqlite").as_uri() + "?mode=ro", uri=True)
    events = defaultdict(list)
    for pid, start, stop, func in db.execute("""
      SELECT (r.globalTid >> 24) & 16777215,r.start,r.end,s.value FROM CUPTI_ACTIVITY_KIND_RUNTIME r
      JOIN StringIds s ON s.id=r.nameId WHERE s.value LIKE 'cudaMallocHost%_v%'
      OR s.value LIKE 'cudaFreeHost%_v%' OR s.value LIKE 'cudaMemcpy_v%'
    """):
        events[pid].append((start, stop, func.split("_v")[0]))
    copies = defaultdict(list)
    for pid, start, stop in db.execute("""
      SELECT p.pid,m.start,m.end FROM CUPTI_ACTIVITY_KIND_MEMCPY m JOIN PROCESSES p USING(globalPid)
      WHERE m.copyKind IN (1,2)
    """):
        copies[pid].append((start, stop))
    rows = []
    all_ranges = defaultdict(lambda: defaultdict(list))
    for pid, seq in windows.items():
        gpu = devices[pid]
        for w in seq:
            a, b = w["start_ns"], w["end_ns"]
            ranges = defaultdict(list)
            ranges["window"] = [(a, b)]
            for start, stop, func in events[pid]:
                if start < b and stop > a:
                    pair = (max(start, a), min(stop, b))
                    ranges[func].append(pair)
                    if func in {"cudaMallocHost", "cudaFreeHost"}:
                        ranges["pinned"].append(pair)
            ranges["dma"] = [(max(x, a), min(y, b)) for x, y in copies[pid] if x < b and y > a]
            for k, v in ranges.items():
                all_ranges[gpu][k].extend(v)
            rows.append(metrics(gpu, pid, w["label"], ranges))
    for gpu, ranges in sorted(all_ranges.items()):
        rows.append(metrics(gpu, "", "union", ranges))
    with (path / "switches.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(*rows[-2:], sep="\n")


def metrics(gpu, pid, stage, ranges):
    row = {"gpu": gpu, "pid": pid, "stage": stage}
    for k in ("window", "cudaMallocHost", "cudaFreeHost", "pinned", "cudaMemcpy", "dma"):
        row[k + "_s"] = round(union(ranges[k]), 6)
    row["malloc_calls"] = len(ranges["cudaMallocHost"])
    row["free_calls"] = len(ranges["cudaFreeHost"])
    row["pinned_pct"] = round(100 * row["pinned_s"] / row["window_s"], 2)
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    main(p.parse_args().path.resolve())
