"""
train_stage2.py

Stage 2: QLoRA fine-tuning on teacher-generated JSON instruction data.
Loads the Stage 1 checkpoint as the starting point.

Usage:
    python train_stage2.py --config config.yaml
"""

import json
import yaml
import argparse
from pathlib import Path
from datasets import Dataset
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)
from peft import LoraConfig, prepare_model_for_kbit_training, PeftModel
from trl import SFTTrainer, SFTConfig


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def format_json_prompt(example: dict) -> str:
    if example["input"].strip():
        return (
            f"### Instruction:\n{example['instruction']}\n\n"
            f"### Input:\n{example['input']}\n\n"
            f"### Response:\n{example['output']}"
        )
    else:
        return (
            f"### Instruction:\n{example['instruction']}\n\n"
            f"### Response:\n{example['output']}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    s2 = cfg["stage2"]
    quant_cfg = cfg["quantization"]

    # Resolve checkpoint path relative to this script's directory
    # so it works on any machine regardless of absolute path
    script_dir = Path(__file__).parent
    checkpoint_path = str(script_dir / s2["base_checkpoint"])

    print("=== Stage 2: Teacher-Generated JSON Fine-Tuning ===")
    print(f"Base checkpoint : {checkpoint_path}")
    print(f"Epochs: {s2['num_train_epochs']}, LR: {s2['learning_rate']}")

    # ── Load dataset ───────────────────────────────────────────────────────────
    data_path = s2["dataset_path"]
    print(f"\nLoading training data from: {data_path}")
    raw_data = load_jsonl(data_path)
    print(f"Training examples: {len(raw_data)}")

    formatted = [{"text": format_json_prompt(ex)} for ex in raw_data]
    dataset = Dataset.from_list(formatted)

    # ── Load base model in 4-bit ───────────────────────────────────────────────
    print(f"\nLoading base model: {cfg['student_model']}")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=quant_cfg["load_in_4bit"],
        bnb_4bit_quant_type=quant_cfg["bnb_4bit_quant_type"],
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(cfg["student_model"])
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        cfg["student_model"],
        quantization_config=bnb_config,
        device_map="auto",
    )

    # ── Load Stage 1 adapter on top of base model ──────────────────────────────
    # is_trainable=True allows continued fine-tuning of the existing adapter
    print(f"Loading Stage 1 adapter from: {checkpoint_path}")
    model = prepare_model_for_kbit_training(model)
    model = PeftModel.from_pretrained(
        model,
        checkpoint_path,
        is_trainable=True,
    )

    # ── Training arguments ─────────────────────────────────────────────────────
    output_dir = Path(s2["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    training_args = SFTConfig(
        output_dir=str(output_dir),
        num_train_epochs=s2["num_train_epochs"],
        per_device_train_batch_size=s2["per_device_train_batch_size"],
        gradient_accumulation_steps=s2["gradient_accumulation_steps"],
        learning_rate=s2["learning_rate"],
        warmup_steps=s2["warmup_steps"],
        logging_steps=s2["logging_steps"],
        save_steps=s2["save_steps"],
        save_total_limit=2,
        bf16=True,
        optim="paged_adamw_8bit",
        lr_scheduler_type="cosine",
        report_to="none",
        max_length=s2["max_seq_length"],
        dataset_text_field="text",
    )

    # ── Train ──────────────────────────────────────────────────────────────────
    # Note: do NOT pass peft_config here — the model is already a PeftModel
    # loaded from the Stage 1 checkpoint. Passing peft_config would conflict.
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        args=training_args,
    )

    print("\n=== Starting Stage 2 training ===")
    trainer.train()

    # ── Save adapter checkpoint ────────────────────────────────────────────────
    final_path = output_dir / "final_adapter"
    trainer.model.save_pretrained(str(final_path))
    tokenizer.save_pretrained(str(final_path))

    print(f"\n=== Stage 2 training complete ===")
    print(f"Adapter checkpoint saved to: {final_path}")


if __name__ == "__main__":
    main()
