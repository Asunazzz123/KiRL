"""Extend the ordered 80-row prompt file without ever using rows 40 through 55 for updates."""

import argparse
import hashlib
import json
from pathlib import Path


def prepare(source, old, output, steps):
    if steps <= 10:
        raise ValueError("Specify the cumulative number of steps after step 10")
    count = 4 * steps + 16
    with source.open(encoding="utf-8") as f:
        # Read by physical lines. Some GSM8K questions contain Unicode line separators.
        rows = [json.loads(next(f)) for _ in range(count)]
    records = []
    for i, row in enumerate(rows):
        prompt = f'Question: {row["question"]}\nShow the calculation and end with "#### <answer>".\nAnswer:'
        label = row["answer"].rsplit("####", 1)[1].strip()
        records.append({"id": i, "prompt": prompt, "label": label})
    if len({r["prompt"] for r in records}) != count:
        raise ValueError("Duplicate prompt in training or evaluation data")
    payload = "".join(json.dumps(row) + "\n" for row in records).encode()
    previous = old.read_bytes()
    if not previous or not payload.startswith(previous[: len(payload)]):
        raise ValueError("Question order or formatting does not match the original run")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as f:
        f.write(payload)
    print("rows", count, "sha256", hashlib.sha256(payload).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path, help="GSM8K training JSONL with question and answer fields")
    p.add_argument("old", type=Path, help="Previous ordered JSONL (id, prompt, label)")
    p.add_argument("output", type=Path)
    p.add_argument("--steps", type=int, default=30)
    args = p.parse_args()
    prepare(args.source, args.old, args.output, args.steps)
