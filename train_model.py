import os
import json
import torch
import pandas as pd
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)
from datasets import Dataset
from sklearn.model_selection import train_test_split
from peft import (
    get_peft_model,
    LoraConfig,
    TaskType,
    prepare_model_for_kbit_training,
    PeftModel,
)

# ---------- CONFIG ----------
BASE_MODEL = "./local_gpt_neo_1.3B"       # original pretrained base
SAVE_DIR = "./vidhya_model"              # where LoRA-finetuned adapters live
DATA_DIR = "./preprocessed_data1"         # folder with *_qa.json files
MAX_LEN = 1024
EPOCHS = 3
BATCH_SIZE = 1
GRAD_ACCUM = 8
LR = 2e-5

# ---------- UTIL: load QA data ----------
def load_qa_data(directory):
    all_data = []
    for file in os.listdir(directory):
        if file.endswith("_qa.json"):
            path = os.path.join(directory, file)
            with open(path, "r", encoding="utf-8") as f:
                try:
                    items = json.load(f)
                except json.JSONDecodeError:
                    print(f"⚠️ Failed to parse {file}, skipping.")
                    continue
                if not isinstance(items, list):
                    continue
                for item in items:
                    q = item.get("input", "").strip()
                    a = item.get("output", "").strip()
                    if q and a:
                        all_data.append({"text": f"Q: {q}\nA: {a}"})
    return pd.DataFrame(all_data)

# ---------- Tokenization helpers ----------
def tokenize(example):
    return tokenizer(
        example["text"],
        truncation=True,
        padding="max_length",
        max_length=MAX_LEN,
    )

def add_labels(example):
    example["labels"] = example["input_ids"]
    return example

# ---------- MAIN ----------
def main():
    global tokenizer

    # Load tokenizer (from adapter if exists, else base)
    tokenizer = AutoTokenizer.from_pretrained(SAVE_DIR if os.path.isdir(SAVE_DIR) else BASE_MODEL)
    tokenizer.pad_token = tokenizer.eos_token

    # Load base model
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto"
    )

    # Prepare for PEFT/LoRA
    model = prepare_model_for_kbit_training(model)

    # LoRA configuration (adjust target_modules if using different architecture)
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)

    # If existing adapter checkpoints are present, load them to continue
    if os.path.isdir(SAVE_DIR):
        try:
            model = PeftModel.from_pretrained(model, SAVE_DIR)
            print(f"✅ Loaded existing LoRA adapter from {SAVE_DIR}")
        except Exception as e:
            print(f"⚠️ Could not load existing adapter, continuing with fresh LoRA: {e}")

    model.print_trainable_parameters()

    # Load and split data
    df = load_qa_data(DATA_DIR)
    if df.empty or len(df) < 2:
        raise ValueError(f"Not enough data to train (found {len(df)} examples).")

    train_df, val_df = train_test_split(df, test_size=0.1, random_state=42)
    train_dataset = Dataset.from_pandas(train_df)
    val_dataset = Dataset.from_pandas(val_df)

    # Tokenize and prepare labels
    train_dataset = train_dataset.map(tokenize, batched=True, remove_columns=["text"])
    train_dataset = train_dataset.map(add_labels, batched=False)
    val_dataset = val_dataset.map(tokenize, batched=True, remove_columns=["text"])
    val_dataset = val_dataset.map(add_labels, batched=False)

    # Training arguments (modern transformers assumed)
    training_args = TrainingArguments(
        output_dir=SAVE_DIR,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        num_train_epochs=EPOCHS,
        learning_rate=LR,
        bf16=torch.cuda.is_available(),  # use bfloat16 on H100
        evaluation_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        logging_dir="./logs",
        logging_steps=50,
        report_to="none",
        optim="adamw_torch_fused",
    )

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    # Resume if checkpoint exists
    resume_checkpoint = None
    if os.path.isdir(SAVE_DIR):
        # HuggingFace saves checkpoints under SAVE_DIR/checkpoint-*
        ckpts = [d for d in os.listdir(SAVE_DIR) if d.startswith("checkpoint")]
        if ckpts:
            latest = sorted(ckpts, key=lambda x: int(x.split("-")[-1]))[-1]
            resume_checkpoint = os.path.join(SAVE_DIR, latest)

    print("🚀 Starting training...")
    trainer.train(resume_from_checkpoint=resume_checkpoint)

    # Save adapter + tokenizer (only LoRA adapter is saved by PEFT)
    model.save_pretrained(SAVE_DIR)
    tokenizer.save_pretrained(SAVE_DIR)
    print(f"✅ Training complete. Adapter saved to {SAVE_DIR}")

if __name__ == "__main__":
    main()
