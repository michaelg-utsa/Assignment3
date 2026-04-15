"""
data/split_dataset.py

Re-splits the full teacher_json_dataset.jsonl into train and eval sets
after all generation runs are complete.

Split strategy:
  - 100 examples for eval (20 per task type, taken from the ORIGINAL
    first 20 per task type — same prompts as before for consistency)
  - Everything else goes to training

Run this once after all generate_more_json.py runs are complete.

Usage:
    python data/split_dataset.py --config config.yaml
"""

import json
import argparse
from pathlib import Path
from collections import defaultdict


def load_config(path: str) -> dict:
    import yaml
    with open(path) as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--eval_per_task", type=int, default=20,
                        help="Number of examples per task type to reserve for eval")
    args = parser.parse_args()

    cfg = load_config(args.config)
    output_file = Path(cfg["teacher_generation"]["output_file"])

    if not output_file.exists():
        print(f"ERROR: {output_file} not found. Run generate_teacher_json.py first.")
        return

    # Load all records
    with open(output_file) as f:
        all_records = [json.loads(line) for line in f if line.strip()]

    print(f"Total records in dataset : {len(all_records)}")

    # Group by task type
    by_task = defaultdict(list)
    for r in all_records:
        by_task[r["task_type"]].append(r)

    for task, records in by_task.items():
        print(f"  {task}: {len(records)} examples")

    # Split: first eval_per_task per task → eval, rest → train
    train_records, eval_records = [], []
    for task, records in by_task.items():
        eval_records.extend(records[:args.eval_per_task])
        train_records.extend(records[args.eval_per_task:])

    train_path = output_file.parent / "teacher_json_train.jsonl"
    eval_path = output_file.parent / "json_eval_held_out.jsonl"

    with open(train_path, "w") as f:
        for r in train_records:
            f.write(json.dumps(r) + "\n")

    with open(eval_path, "w") as f:
        for r in eval_records:
            f.write(json.dumps(r) + "\n")

    print(f"\nSplit complete:")
    print(f"  Training : {len(train_records)} examples → {train_path}")
    print(f"  Eval     : {len(eval_records)} examples → {eval_path}")
    print(f"\nDo NOT use the eval file for training.")


if __name__ == "__main__":
    main()
