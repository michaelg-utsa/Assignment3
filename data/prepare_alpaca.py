"""
data/prepare_alpaca.py

Downloads and prepares the Alpaca-Cleaned dataset.
Splits off a held-out evaluation set that is NEVER used for training.

Usage:
    python data/prepare_alpaca.py --config config.yaml
"""

import json
import random
import argparse
import yaml
from pathlib import Path
from datasets import load_dataset


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def format_example(example: dict) -> dict:
    """Normalize into (instruction, input, output) schema."""
    return {
        "instruction": example.get("instruction", "").strip(),
        "input": example.get("input", "").strip(),
        "output": example.get("output", "").strip(),
    }


def is_valid(example: dict) -> bool:
    """Remove malformed or empty examples."""
    return (
        len(example["instruction"]) > 10
        and len(example["output"]) > 10
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = load_config(args.config)
    random.seed(args.seed)

    eval_size = cfg["stage1"]["eval_split_size"]
    dataset_name = cfg["stage1"]["dataset"]

    print(f"Loading dataset: {dataset_name}")
    raw = load_dataset(dataset_name, split="train")
    print(f"Raw examples: {len(raw)}")

    # Normalize and filter
    examples = [format_example(ex) for ex in raw]
    examples = [ex for ex in examples if is_valid(ex)]
    print(f"After filtering: {len(examples)} examples")

    # Shuffle and split
    random.shuffle(examples)
    eval_set = examples[:eval_size]
    train_set = examples[eval_size:eval_size+10000]

    # Save
    output_dir = Path("data")
    output_dir.mkdir(exist_ok=True)

    train_path = output_dir / "alpaca_train.jsonl"
    eval_path = output_dir / "alpaca_eval_held_out.jsonl"

    with open(train_path, "w") as f:
        for ex in train_set:
            f.write(json.dumps(ex) + "\n")

    with open(eval_path, "w") as f:
        for ex in eval_set:
            f.write(json.dumps(ex) + "\n")

    print(f"\nSaved {len(train_set)} training examples → {train_path}")
    print(f"Saved {len(eval_set)} held-out eval examples → {eval_path}")
    print("\nDo NOT use the eval file for training at any point.")


if __name__ == "__main__":
    main()
