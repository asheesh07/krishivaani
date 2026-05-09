"""
QLoRA fine-tuning script for KrishiVaani — Gemma-2-2B on Telugu agri Q&A.

Run this on a GPU machine (Colab Pro A100 or Lambda H100):
    pip install transformers peft bitsandbytes datasets trl accelerate
    python training/finetune.py --hf-repo your-username/krishivaani-gemma2-2b

After training, the merged model is pushed to HuggingFace Hub.
Set HF_MODEL_ID=your-username/krishivaani-gemma2-2b in .env to use it.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path


HF_BASE_MODEL   = "google/gemma-2-2b-it"
DEFAULT_REPO    = "your-username/krishivaani-gemma2-2b"
DATA_DIR        = Path("training/data")
OUTPUT_DIR      = Path("training/output")

LORA_CONFIG = {
    "r": 16,
    "lora_alpha": 32,
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "lora_dropout": 0.05,
    "bias": "none",
    "task_type": "CAUSAL_LM",
}

TRAINING_ARGS = {
    "num_train_epochs": 3,
    "per_device_train_batch_size": 4,
    "gradient_accumulation_steps": 4,
    "learning_rate": 2e-4,
    "fp16": True,
    "logging_steps": 10,
    "eval_steps": 50,
    "save_steps": 100,
    "warmup_ratio": 0.05,
    "lr_scheduler_type": "cosine",
    "max_seq_length": 1024,
    "report_to": "none",
}


def _format_prompt(example: dict) -> str:
    """Format as Gemma instruction-tuning prompt."""
    instruction = example["instruction"]
    output = example["output"]
    return (
        "<start_of_turn>user\n"
        f"{instruction}\n"
        "<end_of_turn>\n"
        "<start_of_turn>model\n"
        f"{output}\n"
        "<end_of_turn>"
    )


def run_finetune(hf_repo: str, push: bool = True) -> None:
    try:
        import torch
        from datasets import load_dataset
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            TrainingArguments,
        )
        from trl import SFTTrainer
    except ImportError as exc:
        raise ImportError(
            f"Fine-tuning dependencies not installed: {exc}\n"
            "Run: pip install peft bitsandbytes datasets trl accelerate"
        )

    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise EnvironmentError("HF_TOKEN not set")

    # ── Load dataset ─────────────────────────────────────────────────────────
    train_file = str(DATA_DIR / "train.jsonl")
    eval_file  = str(DATA_DIR / "eval.jsonl")
    if not Path(train_file).exists():
        raise FileNotFoundError(
            f"Training data not found at {train_file}\n"
            "Run: python -m training.dataset first"
        )

    dataset = load_dataset("json", data_files={"train": train_file, "eval": eval_file})

    def format_fn(examples):
        return {"text": [_format_prompt({"instruction": i, "output": o})
                         for i, o in zip(examples["instruction"], examples["output"])]}

    dataset = dataset.map(format_fn, batched=True, remove_columns=dataset["train"].column_names)

    # ── Load model in 4-bit ──────────────────────────────────────────────────
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    print(f"[finetune] Loading base model: {HF_BASE_MODEL}")
    tokenizer = AutoTokenizer.from_pretrained(HF_BASE_MODEL, token=hf_token)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        HF_BASE_MODEL,
        quantization_config=bnb_cfg,
        device_map="auto",
        token=hf_token,
    )
    model = prepare_model_for_kbit_training(model)

    # ── Apply LoRA ───────────────────────────────────────────────────────────
    lora_cfg = LoraConfig(**LORA_CONFIG)
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # ── Train ────────────────────────────────────────────────────────────────
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(OUTPUT_DIR),
        evaluation_strategy="steps",
        **{k: v for k, v in TRAINING_ARGS.items() if k != "max_seq_length"},
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset["train"],
        eval_dataset=dataset["eval"],
        args=training_args,
        max_seq_length=TRAINING_ARGS["max_seq_length"],
        dataset_text_field="text",
    )

    print("[finetune] Starting training...")
    trainer.train()
    trainer.save_model(str(OUTPUT_DIR / "final"))

    # ── Merge and push ───────────────────────────────────────────────────────
    if push:
        print(f"[finetune] Merging adapter and pushing to {hf_repo}...")
        from peft import PeftModel
        from transformers import AutoModelForCausalLM

        base = AutoModelForCausalLM.from_pretrained(
            HF_BASE_MODEL, token=hf_token, torch_dtype=torch.float16
        )
        merged = PeftModel.from_pretrained(base, str(OUTPUT_DIR / "final"))
        merged = merged.merge_and_unload()

        merged.push_to_hub(hf_repo, token=hf_token, private=False)
        tokenizer.push_to_hub(hf_repo, token=hf_token)
        print(f"[finetune] ✓ Pushed to https://huggingface.co/{hf_repo}")
        print(f"\nSet in .env:\n  HF_MODEL_ID={hf_repo}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-repo", default=DEFAULT_REPO)
    parser.add_argument("--no-push", action="store_true")
    args = parser.parse_args()
    run_finetune(args.hf_repo, push=not args.no_push)
