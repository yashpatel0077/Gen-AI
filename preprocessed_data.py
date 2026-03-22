import os
import json
import re
import nltk
from nltk.tokenize import sent_tokenize
from transformers import AutoTokenizer

nltk.download('punkt', quiet=True)

# --- Paths ---
DATA_DIR = "./data1"
OUTPUT_DIR = "./preprocessed_data1"

# --- Load tokenizer ---
try:
    tokenizer = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-v0.1")
    tokenizer.pad_token = tokenizer.eos_token
except Exception as e:
    print(f"❌ Error loading tokenizer: {e}")
    tokenizer = None

# --- Clean content ---
def clean_text(text):
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"\[[^\]]*\]", "", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^a-zA-Z0-9.,!?;:\-\n ]", "", text)
    return text.strip()

# --- Generate Q&A using title and content ---
def generate_qa_pairs(item, max_len=512):
    qa_pairs = []
    
    title = item.get("title", "").strip()
    content = item.get("content", "").strip()

    if not title or not content:
        return qa_pairs

    content = clean_text(content)
    if not content or len(content.split()) < 5:
        return qa_pairs

    prompt_templates = [
        f"What is {title}?",
        f"Explain the concept of {title}.",
        f"Can you describe {title}?",
        f"Briefly explain {title}.",
        f"What does {title} mean?"
    ]

    for prompt in prompt_templates:
        qa_pairs.append({
            "input": prompt,
            "output": content
        })
    
    return qa_pairs

# --- Process JSON file ---
def process_file(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    qa_data = []
    if isinstance(data, list):
        for item in data:
            if isinstance(item, dict):
                qa_data.extend(generate_qa_pairs(item))
    return qa_data

# --- Save processed Q&A ---
def save_data(data, out_filename):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, out_filename)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"✅ Saved {len(data)} Q&A pairs to {path}")

# --- Main ---
def main():
    if not os.path.exists(DATA_DIR):
        print(f"❌ Data folder not found: {DATA_DIR}")
        return

    for filename in os.listdir(DATA_DIR):
        if filename.endswith(".json"):
            try:
                print(f"🔄 Processing {filename}...")
                file_path = os.path.join(DATA_DIR, filename)
                qa_data = process_file(file_path)
                if qa_data:
                    out_name = filename.replace(".json", "_qa.json")
                    save_data(qa_data, out_name)
                else:
                    print(f"⚠️ No valid Q&A pairs found in {filename}")
            except Exception as e:
                print(f"⚠️ Error processing {filename}: {e}")

if __name__ == "__main__":
    main()
