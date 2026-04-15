"""
evaluate_metrics.py

Computes automatic metrics for all checkpoint outputs:

Alpaca eval:
  - ROUGE-1, ROUGE-2, ROUGE-L
  - BERTScore
  - Average output length
  - Task completion rate

JSON eval:
  - JSON validity rate
  - Schema compliance rate (key presence check)
  - Exact match accuracy
  - Field-level F1 (for extraction tasks)
  - Common error taxonomy

Usage:
    python evaluate_metrics.py --config config.yaml
"""

import json
import yaml
import argparse
import re
from pathlib import Path
from collections import defaultdict, Counter

from rouge_score import rouge_scorer
from bert_score import score as bert_score_fn


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


# ── JSON evaluation helpers ────────────────────────────────────────────────────

def is_valid_json(text: str) -> bool:
    try:
        json.loads(text)
        return True
    except (json.JSONDecodeError, ValueError):
        return False


def extract_json(text: str) -> dict | list | None:
    text = text.strip()
    text = re.sub(r"```json\s*", "", text)
    text = re.sub(r"```\s*", "", text)
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return None


def get_json_keys(obj, prefix="") -> set:
    """Recursively get all keys from a JSON object."""
    keys = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            full_key = f"{prefix}.{k}" if prefix else k
            keys.add(full_key)
            keys.update(get_json_keys(v, full_key))
    elif isinstance(obj, list):
        for item in obj:
            keys.update(get_json_keys(item, prefix))
    return keys


def field_level_f1(expected: dict | list, generated: dict | list) -> dict:
    """Compute field-level precision, recall, F1 based on key overlap."""
    expected_keys = get_json_keys(expected)
    generated_keys = get_json_keys(generated)

    if not expected_keys:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    tp = len(expected_keys & generated_keys)
    precision = tp / len(generated_keys) if generated_keys else 0.0
    recall = tp / len(expected_keys) if expected_keys else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {"precision": precision, "recall": recall, "f1": f1}


def categorize_json_error(text: str) -> str:
    """Categorize the type of JSON error."""
    text = text.strip()
    if not text:
        return "empty_output"
    if text.count("{") != text.count("}"):
        return "mismatched_braces"
    if text.count("[") != text.count("]"):
        return "mismatched_brackets"
    if "'" in text and '"' not in text:
        return "single_quotes"
    if re.search(r'\bTrue\b|\bFalse\b|\bNone\b', text):
        return "python_literals"
    if text.endswith(",}") or text.endswith(",]"):
        return "trailing_comma"
    return "other_syntax_error"


# ── Alpaca metrics ─────────────────────────────────────────────────────────────

def evaluate_alpaca(records: list[dict]) -> dict:
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    rouge1_scores, rouge2_scores, rougeL_scores = [], [], []
    output_lengths = []
    task_completions = []

    references, hypotheses = [], []

    for rec in records:
        expected = rec.get("expected", "")
        generated = rec.get("generated", "")

        if not expected or not generated:
            continue

        scores = scorer.score(expected, generated)
        rouge1_scores.append(scores["rouge1"].fmeasure)
        rouge2_scores.append(scores["rouge2"].fmeasure)
        rougeL_scores.append(scores["rougeL"].fmeasure)

        output_lengths.append(len(generated.split()))
        task_completions.append(1 if len(generated.strip()) > 10 else 0)

        references.append(expected)
        hypotheses.append(generated)

    # BERTScore
    print("  Computing BERTScore (this may take a moment)...")
    P, R, F1 = bert_score_fn(hypotheses, references, lang="en", verbose=False)
    bert_f1 = F1.mean().item()

    return {
        "rouge1": round(sum(rouge1_scores) / len(rouge1_scores), 4) if rouge1_scores else 0,
        "rouge2": round(sum(rouge2_scores) / len(rouge2_scores), 4) if rouge2_scores else 0,
        "rougeL": round(sum(rougeL_scores) / len(rougeL_scores), 4) if rougeL_scores else 0,
        "bert_score_f1": round(bert_f1, 4),
        "avg_output_length": round(sum(output_lengths) / len(output_lengths), 1) if output_lengths else 0,
        "task_completion_rate": round(sum(task_completions) / len(task_completions), 4) if task_completions else 0,
        "n": len(rouge1_scores),
    }


# ── JSON metrics ───────────────────────────────────────────────────────────────

def evaluate_json(records: list[dict]) -> dict:
    valid_count = 0
    exact_match_count = 0
    error_types = Counter()
    field_f1_scores = []
    schema_compliant = 0

    for rec in records:
        generated = rec.get("generated", "")
        expected_str = rec.get("expected", "")

        if is_valid_json(generated):
            valid_count += 1

            gen_obj = extract_json(generated)
            exp_obj = extract_json(expected_str)

            # Exact match
            if gen_obj is not None and exp_obj is not None:
                if gen_obj == exp_obj:
                    exact_match_count += 1

                # Field-level F1
                f1 = field_level_f1(exp_obj, gen_obj)
                field_f1_scores.append(f1["f1"])

                # Schema compliance: check if generated has at least
                # all top-level keys from expected
                if isinstance(exp_obj, dict) and isinstance(gen_obj, dict):
                    expected_keys = set(exp_obj.keys())
                    generated_keys = set(gen_obj.keys())
                    if expected_keys.issubset(generated_keys):
                        schema_compliant += 1
                elif isinstance(exp_obj, list) and isinstance(gen_obj, list):
                    schema_compliant += 1  # both are arrays, basic compliance
        else:
            error_types[categorize_json_error(generated)] += 1

    n = len(records)
    return {
        "json_validity_rate": round(valid_count / n, 4) if n else 0,
        "schema_compliance_rate": round(schema_compliant / n, 4) if n else 0,
        "exact_match_accuracy": round(exact_match_count / n, 4) if n else 0,
        "field_level_f1": round(sum(field_f1_scores) / len(field_f1_scores), 4) if field_f1_scores else 0,
        "error_taxonomy": dict(error_types.most_common()),
        "n": n,
    }


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    script_dir = Path(__file__).parent
    output_dir = script_dir / "outputs"
    results_path = output_dir / "metrics_results.json"

    checkpoints = ["checkpoint0_base", "checkpoint1_alpaca", "checkpoint2_json"]
    all_results = {}

    for ckpt in checkpoints:
        print(f"\n{'='*50}")
        print(f"Evaluating: {ckpt}")
        print(f"{'='*50}")

        results = {}

        # Alpaca metrics
        alpaca_path = output_dir / f"{ckpt}_alpaca.jsonl"
        if alpaca_path.exists():
            print("  Computing Alpaca metrics...")
            alpaca_records = load_jsonl(str(alpaca_path))
            results["alpaca"] = evaluate_alpaca(alpaca_records)
            print(f"    ROUGE-L:     {results['alpaca']['rougeL']}")
            print(f"    BERTScore:   {results['alpaca']['bert_score_f1']}")
            print(f"    Avg length:  {results['alpaca']['avg_output_length']} tokens")
        else:
            print(f"  Skipping Alpaca — file not found: {alpaca_path}")

        # JSON metrics
        json_path = output_dir / f"{ckpt}_json.jsonl"
        if json_path.exists():
            print("  Computing JSON metrics...")
            json_records = load_jsonl(str(json_path))
            results["json"] = evaluate_json(json_records)
            print(f"    JSON validity:   {results['json']['json_validity_rate']:.1%}")
            print(f"    Schema comply:   {results['json']['schema_compliance_rate']:.1%}")
            print(f"    Exact match:     {results['json']['exact_match_accuracy']:.1%}")
            print(f"    Field F1:        {results['json']['field_level_f1']:.4f}")
            if results["json"]["error_taxonomy"]:
                print(f"    Error types:     {results['json']['error_taxonomy']}")
        else:
            print(f"  Skipping JSON — file not found: {json_path}")

        all_results[ckpt] = results

    # Save all results
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\n=== Metrics saved to: {results_path} ===")

    # Print summary table
    print("\n" + "="*70)
    print("SUMMARY TABLE")
    print("="*70)
    print(f"{'Checkpoint':<25} {'ROUGE-L':>8} {'BERTScore':>10} {'JSON Valid':>11} {'Exact Match':>12}")
    print("-"*70)
    for ckpt, res in all_results.items():
        rougeL = res.get("alpaca", {}).get("rougeL", "N/A")
        bert = res.get("alpaca", {}).get("bert_score_f1", "N/A")
        json_valid = res.get("json", {}).get("json_validity_rate", "N/A")
        exact = res.get("json", {}).get("exact_match_accuracy", "N/A")

        rougeL_str = f"{rougeL:.4f}" if isinstance(rougeL, float) else rougeL
        bert_str = f"{bert:.4f}" if isinstance(bert, float) else bert
        json_valid_str = f"{json_valid:.1%}" if isinstance(json_valid, float) else json_valid
        exact_str = f"{exact:.1%}" if isinstance(exact, float) else exact

        print(f"{ckpt:<25} {rougeL_str:>8} {bert_str:>10} {json_valid_str:>11} {exact_str:>12}")


if __name__ == "__main__":
    main()
