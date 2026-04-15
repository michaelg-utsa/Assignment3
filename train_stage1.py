"""
train_stage1.py

Stage 1: QLoRA fine-tuning of the student model on Alpaca instruction data.

After training, the LoRA adapter checkpoint is saved to checkpoints/stage1/.
This checkpoint is the starting point for Stage 2.

Usage:
    python train_stage1.py --config config.yaml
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
from peft import LoraConfig, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def format_alpaca_prompt(example: dict) -> str:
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
    s1 = cfg["stage1"]
    lora_cfg = cfg["lora"]
    quant_cfg = cfg["quantization"]

    print("=== Stage 1: Alpaca Fine-Tuning ===")
    print(f"Student model: {cfg['student_model']}")
    print(f"Epochs: {s1['num_train_epochs']}, LR: {s1['learning_rate']}")

    # ── Load dataset ───────────────────────────────────────────────────────────
    data_path = "data/alpaca_train.jsonl"
    print(f"\nLoading training data from: {data_path}")
    raw_data = load_jsonl(data_path)
    print(f"Training examples: {len(raw_data)}")

    formatted = [{"text": format_alpaca_prompt(ex)} for ex in raw_data]
    dataset = Dataset.from_list(formatted)

    # ── Load model in 4-bit ────────────────────────────────────────────────────
    print(f"\nLoading model: {cfg['student_model']}")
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
        trust_remote_code=True,
    )

    model = prepare_model_for_kbit_training(model)

    # ── LoRA config ────────────────────────────────────────────────────────────
    lora_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["alpha"],
        target_modules=lora_cfg["target_modules"],
        lora_dropout=lora_cfg["dropout"],
        bias="none",
        task_type=lora_cfg["task_type"],
    )

    # ── Training arguments ─────────────────────────────────────────────────────
    output_dir = Path(s1["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    training_args = SFTConfig(
        output_dir=str(output_dir),
        num_train_epochs=s1["num_train_epochs"],
        per_device_train_batch_size=s1["per_device_train_batch_size"],
        gradient_accumulation_steps=s1["gradient_accumulation_steps"],
        learning_rate=s1["learning_rate"],
        warmup_steps=s1["warmup_steps"],
        logging_steps=s1["logging_steps"],
        save_steps=s1["save_steps"],
        save_total_limit=2,
        bf16=True,
        optim="paged_adamw_8bit",
        lr_scheduler_type="cosine",
        report_to="none",
        max_length=s1["max_seq_length"],
        dataset_text_field="text",
    )

    # ── Train ──────────────────────────────────────────────────────────────────
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        args=training_args,
        peft_config=lora_config,
    )

    print("\n=== Starting Stage 1 training ===")
    trainer.train()

    # ── Save adapter checkpoint ────────────────────────────────────────────────
    final_path = output_dir / "final_adapter"
    trainer.model.save_pretrained(str(final_path))
    tokenizer.save_pretrained(str(final_path))

    print(f"\n=== Stage 1 training complete ===")
    print(f"Adapter checkpoint saved to: {final_path}")
    print("This checkpoint is the starting point for Stage 2.")


if __name__ == "__main__":
    main()