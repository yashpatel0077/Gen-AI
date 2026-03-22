import os
import json
import torch
import pandas as pd
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling
)
from datasets import Dataset
from sklearn.model_selection import train_test_split
from peft import get_peft_model, LoraConfig, TaskType, prepare_model_for_kbit_training

# --- Config ---
FIRST_TRAIN = False  # True = start from base model, False = continue training

BASE_MODEL = "./local_deepseek"
FINE_TUNED_MODEL = "./vidhya_model_heavy"
MODEL_NAME = BASE_MODEL if FIRST_TRAIN else FINE_TUNED_MODEL

DATA_DIR = "./preprocessed_data1"  # folder with *_qa.json files
SAVE_DIR = "./vidhya_model_heavy"
MAX_LEN = 512

# --- Load QA data ---
def load_qa_data(directory):
    all_data = []
    for file in os.listdir(directory):
        if file.endswith("_qa.json"):
            with open(os.path.join(directory, file), "r", encoding="utf-8") as f:
                try:
                    data = json.load(f)
                    for item in data:
                        q = item.get("input", "").strip()
                        a = item.get("output", "").strip()
                        if q and a:
                            all_data.append({"text": f"Q: {q}\nA: {a}"})
                except json.JSONDecodeError:
                    print(f"Warning: Failed to decode JSON in file {file}. Skipping.")
    return pd.DataFrame(all_data)

# --- Tokenize ---
def tokenize(example):
    return tokenizer(
        example["text"],
        truncation=True,
        padding="max_length",
        max_length=MAX_LEN
    )

# --- Main ---
def main():
    global tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )

    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    df = load_qa_data(DATA_DIR)
    train_df, val_df = train_test_split(df, test_size=0.1, random_state=42)

    train_ds = Dataset.from_pandas(train_df)
    val_ds = Dataset.from_pandas(val_df)

    train_ds = train_ds.map(tokenize, batched=True, remove_columns=["text"])
    val_ds = val_ds.map(tokenize, batched=True, remove_columns=["text"])

    def set_labels(example):
        example["labels"] = example["input_ids"]
        return example

    train_ds = train_ds.map(set_labels, batched=False)
    val_ds = val_ds.map(set_labels, batched=False)

    training_args = TrainingArguments(
        output_dir=SAVE_DIR,
        num_train_epochs=3,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=8,
        save_total_limit=2,
        learning_rate=2e-5,
        bf16=True,
        logging_dir="./logs",
        report_to="none",
        optim="adamw_torch_fused"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        data_collator=DataCollatorForLanguageModeling(
            tokenizer=tokenizer, mlm=False
        )
    )

    print(f"🚀 Starting {'first training' if FIRST_TRAIN else 'continuous training'} with bfloat16...")
    trainer.train()

    print(f"✅ Saving fine-tuned model with LoRA to: {SAVE_DIR}")
    model.save_pretrained(SAVE_DIR)
    tokenizer.save_pretrained(SAVE_DIR)

if __name__ == "__main__":
    main()
