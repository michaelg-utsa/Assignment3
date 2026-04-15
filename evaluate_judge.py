"""
evaluate_judge.py

LLM-as-a-Judge evaluation using the UTSA API.

For each prompt in the eval sets, the judge compares responses from two
checkpoints across six dimensions:
  - Instruction Following
  - Correctness
  - Clarity
  - Completeness
  - Structured Output Validity (JSON tasks only)
  - Hallucination / Fabrication Risk

Comparisons run:
  - Checkpoint 0 vs Checkpoint 1 (Alpaca + JSON)
  - Checkpoint 1 vs Checkpoint 2 (Alpaca + JSON)
  - Checkpoint 0 vs Checkpoint 2 (Alpaca + JSON)

Outputs are saved to:
  outputs/judge_results.jsonl
  outputs/judge_summary.json

Usage:
    python evaluate_judge.py --config config.yaml
"""

import json
import yaml
import argparse
import random
import time
from pathlib import Path
from collections import defaultdict
from openai import OpenAI
from tqdm import tqdm


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_prompt_template(name: str) -> str:
    """Load a prompt template from the prompts/ directory."""
    prompts_dir = Path(__file__).parent / "prompts"
    return (prompts_dir / name).read_text().strip()


def build_judge_prompt(
    instruction: str,
    input_text: str,
    response_a: str,
    response_b: str,
    eval_type: str,
) -> str:
    user_template = load_prompt_template("judge_user.txt")

    input_block = f"Input: {input_text}" if input_text.strip() else ""

    json_criterion = ""
    if eval_type == "json":
        json_criterion = '"structured_output_validity_a": <integer 1-5, how valid and well-formed is the JSON in Response A>,\n  "structured_output_validity_b": <integer 1-5, how valid and well-formed is the JSON in Response B>,'

    return (
        user_template
        .replace("{instruction}", instruction)
        .replace("{input_block}", input_block)
        .replace("{response_a}", response_a)
        .replace("{response_b}", response_b)
        .replace("{json_criterion}", json_criterion)
    )


def call_judge(client, model, system_prompt, user_prompt, max_tokens):
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=max_tokens,
        temperature=0.0,
    )
    return response.choices[0].message.content


def parse_judge_response(text: str) -> dict | None:
    text = text.strip()
    import re
    text = re.sub(r"```json\s*", "", text)
    text = re.sub(r"```\s*", "", text)
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        # Try to find JSON object in response
        start = text.find("{")
        end = text.rfind("}") + 1
        if start != -1 and end > start:
            try:
                return json.loads(text[start:end])
            except (json.JSONDecodeError, ValueError):
                return None
    return None


def compute_avg_scores(result: dict, suffix: str) -> float:
    keys = [
        f"instruction_following_{suffix}",
        f"correctness_{suffix}",
        f"clarity_{suffix}",
        f"completeness_{suffix}",
        f"hallucination_risk_{suffix}",
    ]
    scores = [result[k] for k in keys if k in result and isinstance(result[k], (int, float))]
    return sum(scores) / len(scores) if scores else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--max_prompts", type=int, default=None,
                        help="Limit number of prompts per comparison (for testing)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    cfg = load_config(args.config)
    api_cfg = cfg["utsa_api"]
    judge_model = cfg["judge_model"]
    script_dir = Path(__file__).parent
    output_dir = script_dir / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)

    client = OpenAI(
        api_key=api_cfg["api_key"],
        base_url=api_cfg["base_url"],
    )

    # Define all pairwise comparisons
    comparisons = [
        ("checkpoint0_base", "checkpoint1_alpaca"),
        ("checkpoint1_alpaca", "checkpoint2_json"),
        ("checkpoint0_base", "checkpoint2_json"),
    ]
    eval_types = ["alpaca", "json"]

    results_path = output_dir / "judge_results.jsonl"
    summary = defaultdict(lambda: {"wins_a": 0, "wins_b": 0, "ties": 0,
                                    "total": 0, "avg_score_a": [], "avg_score_b": []})

    with open(results_path, "w") as out_f:
        for ckpt_a, ckpt_b in comparisons:
            for eval_type in eval_types:
                path_a = output_dir / f"{ckpt_a}_{eval_type}.jsonl"
                path_b = output_dir / f"{ckpt_b}_{eval_type}.jsonl"

                if not path_a.exists() or not path_b.exists():
                    print(f"Skipping {ckpt_a} vs {ckpt_b} ({eval_type}) — files not found")
                    continue

                records_a = load_jsonl(str(path_a))
                records_b = load_jsonl(str(path_b))

                # Match records by instruction
                paired = []
                b_by_instruction = {r["instruction"]: r for r in records_b}
                for rec_a in records_a:
                    rec_b = b_by_instruction.get(rec_a["instruction"])
                    if rec_b:
                        paired.append((rec_a, rec_b))

                if args.max_prompts:
                    paired = paired[:args.max_prompts]

                comparison_key = f"{ckpt_a}_vs_{ckpt_b}_{eval_type}"
                print(f"\n── {comparison_key} ({len(paired)} pairs) ──")

                for i, (rec_a, rec_b) in enumerate(tqdm(paired, desc=comparison_key)):
                    # Randomly swap A/B to reduce ordering bias
                    swapped = random.random() > 0.5
                    if swapped:
                        rec_a, rec_b = rec_b, rec_a
                        actual_a, actual_b = ckpt_b, ckpt_a
                    else:
                        actual_a, actual_b = ckpt_a, ckpt_b

                    prompt = build_judge_prompt(
                        instruction=rec_a["instruction"],
                        input_text=rec_a.get("input", ""),
                        response_a=rec_a["generated"],
                        response_b=rec_b["generated"],
                        eval_type=eval_type,
                    )

                    try:
                        raw_response = call_judge(
                            client, judge_model,
                            load_prompt_template("judge_system.txt"), prompt,
                            cfg["evaluation"]["judge_max_new_tokens"],
                        )
                        judge_result = parse_judge_response(raw_response)
                    except Exception as e:
                        print(f"  API error on prompt {i}: {e}")
                        time.sleep(2)
                        continue

                    if judge_result is None:
                        print(f"  Could not parse judge response for prompt {i}")
                        continue

                    # Unswap winner if we swapped A/B
                    winner = judge_result.get("winner", "tie")
                    if swapped:
                        if winner == "A":
                            winner = "B"
                        elif winner == "B":
                            winner = "A"

                    record = {
                        "prompt_id": f"{comparison_key}_{i:04d}",
                        "checkpoint_a": actual_a,
                        "checkpoint_b": actual_b,
                        "eval_type": eval_type,
                        "instruction": rec_a["instruction"],
                        "response_a_scores": {
                            k.replace("_a", ""): v
                            for k, v in judge_result.items()
                            if k.endswith("_a") and isinstance(v, (int, float))
                        },
                        "response_b_scores": {
                            k.replace("_b", ""): v
                            for k, v in judge_result.items()
                            if k.endswith("_b") and isinstance(v, (int, float))
                        },
                        "winner": winner,
                        "justification": judge_result.get("justification", ""),
                    }

                    out_f.write(json.dumps(record) + "\n")
                    out_f.flush()

                    # Accumulate summary stats
                    key = f"{ckpt_a}_vs_{ckpt_b}_{eval_type}"
                    summary[key]["total"] += 1
                    if winner == "A":
                        summary[key]["wins_a"] += 1
                    elif winner == "B":
                        summary[key]["wins_b"] += 1
                    else:
                        summary[key]["ties"] += 1

                    avg_a = compute_avg_scores(judge_result, "a")
                    avg_b = compute_avg_scores(judge_result, "b")
                    summary[key]["avg_score_a"].append(avg_a)
                    summary[key]["avg_score_b"].append(avg_b)

    # Finalize summary
    final_summary = {}
    for key, stats in summary.items():
        n = stats["total"]
        final_summary[key] = {
            "total_comparisons": n,
            "wins_a": stats["wins_a"],
            "wins_b": stats["wins_b"],
            "ties": stats["ties"],
            "win_rate_a": round(stats["wins_a"] / n, 4) if n else 0,
            "win_rate_b": round(stats["wins_b"] / n, 4) if n else 0,
            "tie_rate": round(stats["ties"] / n, 4) if n else 0,
            "avg_score_a": round(sum(stats["avg_score_a"]) / len(stats["avg_score_a"]), 4) if stats["avg_score_a"] else 0,
            "avg_score_b": round(sum(stats["avg_score_b"]) / len(stats["avg_score_b"]), 4) if stats["avg_score_b"] else 0,
        }

    summary_path = output_dir / "judge_summary.json"
    with open(summary_path, "w") as f:
        json.dump(final_summary, f, indent=2)

    print(f"\n=== Judge evaluation complete ===")
    print(f"Results saved to: {results_path}")
    print(f"Summary saved to: {summary_path}")

    # Print summary table
    print("\n" + "="*80)
    print("JUDGE SUMMARY")
    print("="*80)
    for key, stats in final_summary.items():
        parts = key.split("_vs_")
        a_name = parts[0]
        rest = parts[1].rsplit("_", 1)
        b_name, eval_type = rest[0], rest[1]
        print(f"\n{a_name} vs {b_name} [{eval_type}]")
        print(f"  Win rate A: {stats['win_rate_a']:.1%}  |  Win rate B: {stats['win_rate_b']:.1%}  |  Ties: {stats['tie_rate']:.1%}")
        print(f"  Avg score A: {stats['avg_score_a']:.2f}  |  Avg score B: {stats['avg_score_b']:.2f}")


if __name__ == "__main__":
    main()
