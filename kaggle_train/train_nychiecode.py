"""NychieCode — Qwen2.5-Coder-0.5B-Instruct LoRA Fine-Tuning Pipeline for Kaggle GPU."""

import json
import subprocess
import sys
from pathlib import Path

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "transformers", "peft", "datasets", "accelerate"])

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer, DataCollatorForLanguageModeling

MODEL_ID = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
OUT_DIR = Path("/kaggle/working/nychiecode_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train[:4000]")

    def fmt(ex):
        prompt = f"### Instruction:\n{ex['instruction']}\n{ex.get('input', '')}\n### Response:\n{ex['output']}"
        tok = tokenizer(prompt, truncation=True, max_length=512, padding="max_length")
        tok["labels"] = tok["input_ids"].copy()
        return tok

    tokenized = ds.map(fmt, remove_columns=ds.column_names)
    args = TrainingArguments(
        output_dir=str(OUT_DIR / "ckpt"),
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        num_train_epochs=1,
        learning_rate=2e-4,
        fp16=torch.cuda.is_available(),
        logging_steps=50,
        save_strategy="no",
        report_to="none",
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )
    trainer.train()

    merged = model.merge_and_unload()
    merged.save_pretrained(OUT_DIR / "merged_hf")
    tokenizer.save_pretrained(OUT_DIR / "merged_hf")
    (OUT_DIR / "metrics.json").write_text(json.dumps({"base_model": MODEL_ID, "samples": len(tokenized), "status": "trained"}))
    print("NychieCode training complete:", OUT_DIR / "merged_hf")


if __name__ == "__main__":
    main()
