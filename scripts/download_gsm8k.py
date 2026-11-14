"""Download GSM8K from HuggingFace Hub to data/gsm8k/ as JSONL files."""
import json
from pathlib import Path


def main() -> None:
    from datasets import load_dataset

    out_dir = Path(__file__).resolve().parents[1] / "data" / "gsm8k"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading openai/gsm8k from HuggingFace Hub...")
    ds = load_dataset("openai/gsm8k", "main")

    for split, name in [("train", "train"), ("test", "test")]:
        path = out_dir / f"{name}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for row in ds[split]:
                f.write(json.dumps({"question": row["question"], "answer": row["answer"]}) + "\n")
        print(f"Wrote {len(ds[split])} rows to {path}")

    print("Done.")


if __name__ == "__main__":
    main()
