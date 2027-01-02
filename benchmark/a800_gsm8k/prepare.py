"""Create the fixed, ordered GSM8K workload for all three trainers."""

import hashlib
import json
import sys
from pathlib import Path

from transformers import AutoTokenizer


def prepare(source, root, model):
    tok = AutoTokenizer.from_pretrained(model)
    data = json.loads(source.read_text())[:80]
    assert len({d["question"] for d in data}) == 80
    sizes = []
    with (root / "train.jsonl").open("w") as fd:
        for i, row in enumerate(data):
            prompt = f'Question: {row["question"]}\nShow the calculation and end with "#### <answer>".\nAnswer:'
            sizes.append(len(tok.encode(prompt)))
            label = row["answer"].rsplit("####", 1)[1].strip()
            print(json.dumps({"id": i, "prompt": prompt, "label": label}), file=fd)
    assert max(sizes) <= 512
    print("prompt lengths", min(sizes), sum(sizes), max(sizes))
    for f in source, root / "train.jsonl":
        print(hashlib.sha256(f.read_bytes()).hexdigest(), f)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
