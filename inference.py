"""
inference.py

Generates responses from all three checkpoints on both eval sets.

Checkpoints:
  0 — base model (untuned)
  1 — after Stage 1 Alpaca fine-tuning
  2 — after Stage 2 JSON fine-tuning

Outputs are saved to:
  outputs/checkpoint0_base_alpaca.jsonl
  outputs/checkpoint0_base_json.jsonl
  outputs/checkpoint1_alpaca_alpaca.jsonl
  outputs/checkpoint1_alpaca_json.jsonl
  outputs/checkpoint2_json_alpaca.jsonl
  outputs/checkpoint2_json_json.jsonl

Usage:
    python inference.py --config config.yaml
"""

import json
import yaml
import argparse
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
from tqdm import tqdm


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def format_prompt(example: dict) -> str:
    if example.get("input", "").strip():
        return (
            f"### Instruction:\n{example['instruction']}\n\n"
            f"### Input:\n{example['input']}\n\n"
            f"### Response:\n"
        )
    else:
        return (
            f"### Instruction:\n{example['instruction']}\n\n"
            f"### Response:\n"
        )


def load_model(base_model_name: str, adapter_path: str | None, bnb_config):
    """Load base model, optionally with a LoRA adapter on top."""
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        quantization_config=bnb_config,
        device_map="auto",
    )

    if adapter_path is not None:
        print(f"  Loading adapter: {adapter_path}")
        model = PeftModel.from_pretrained(model, adapter_path)

    model.eval()
    return model, tokenizer


def generate_responses(
    model,
    tokenizer,
    examples: list[dict],
    max_new_tokens: int,
    batch_size: int = 2,
) -> list[str]:
    """Generate responses for a list of examples."""
    responses = []

    for i in tqdm(range(0, len(examples), batch_size)):
        batch = examples[i:i + batch_size]
        prompts = [format_prompt(ex) for ex in batch]

        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024,
        ).to(model.device)

        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        for j in range(len(batch)):
            input_len = inputs["input_ids"].shape[1]
            new_tokens = output_ids[j][input_len:]
            response = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            responses.append(response)

    return responses


def save_outputs(
    examples: list[dict],
    responses: list[str],
    checkpoint_name: str,
    eval_type: str,
    output_dir: Path,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{checkpoint_name}_{eval_type}.jsonl"

    with open(output_path, "w") as f:
        for ex, resp in zip(examples, responses):
            record = {
                "instruction": ex["instruction"],
                "input": ex.get("input", ""),
                "expected": ex.get("output", ""),
                "generated": resp,
                "checkpoint": checkpoint_name,
                "eval_type": eval_type,
            }
            f.write(json.dumps(record) + "\n")

    print(f"  Saved {len(responses)} responses → {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--batch_size", type=int, default=2)
    args = parser.parse_args()

    cfg = load_config(args.config)
    eval_cfg = cfg["evaluation"]
    script_dir = Path(__file__).parent
    output_dir = script_dir / "outputs"

    print("Loading eval datasets...")
    alpaca_examples = load_jsonl(eval_cfg["alpaca_eval_prompts"])
    json_examples = load_jsonl(eval_cfg["json_eval_prompts"])
    print(f"  Alpaca eval: {len(alpaca_examples)} examples")
    print(f"  JSON eval:   {len(json_examples)} examples")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    checkpoints = [
        {
            "name": "checkpoint0_base",
            "adapter": None,
        },
        {
            "name": "checkpoint1_alpaca",
            "adapter": str(script_dir / cfg["stage1"]["output_dir"] / "final_adapter"),
        },
        {
            "name": "checkpoint2_json",
            "adapter": str(script_dir / cfg["stage2"]["output_dir"] / "final_adapter"),
        },
    ]

    for ckpt in checkpoints:
        print(f"\n{'='*50}")
        print(f"Checkpoint: {ckpt['name']}")
        print(f"{'='*50}")

        model, tokenizer = load_model(
            cfg["student_model"],
            ckpt["adapter"],
            bnb_config,
        )

        print("\nGenerating Alpaca eval responses...")
        alpaca_responses = generate_responses(
            model, tokenizer, alpaca_examples,
            max_new_tokens=eval_cfg["max_new_tokens"],
            batch_size=args.batch_size,
        )
        save_outputs(alpaca_examples, alpaca_responses, ckpt["name"], "alpaca", output_dir)

        print("\nGenerating JSON eval responses...")
        json_responses = generate_responses(
            model, tokenizer, json_examples,
            max_new_tokens=eval_cfg["max_new_tokens"],
            batch_size=args.batch_size,
        )
        save_outputs(json_examples, json_responses, ckpt["name"], "json", output_dir)

        del model
        torch.cuda.empty_cache()

    print("\n=== Inference complete ===")
    print(f"All outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
