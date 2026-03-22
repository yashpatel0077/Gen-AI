from flask import Flask, request, jsonify
from flask_cors import CORS
from transformers import GPT2TokenizerFast, GPTNeoForCausalLM
import torch
import re

app = Flask(__name__)
CORS(app)  # Enable cross-origin access for frontend

# Load fine-tuned model
model_dir = "./vidhya_model"

try:
    tokenizer = GPT2TokenizerFast.from_pretrained(model_dir)
    model = GPTNeoForCausalLM.from_pretrained(model_dir)
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    print("✅ Model loaded successfully.")

except Exception as e:
    print(f"❌ Failed to load model: {e}")
    exit()

# Chat endpoint
@app.route("/api/ask", methods=["POST"])
def ask():
    try:
        data = request.get_json()
        question = data.get("question", "").strip()

        if not question:
            return jsonify({"error": "Question is empty."}), 400

        input_text = f"Q: {question}\nA:"
        inputs = tokenizer(input_text, return_tensors="pt", padding=True)
        input_ids = inputs["input_ids"].to(device)
        attention_mask = inputs["attention_mask"].to(device)

        with torch.no_grad():
            output = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_length=300,
                top_p=0.95,
                top_k=50,
                temperature=0.7,
                no_repeat_ngram_size=2,
                pad_token_id=tokenizer.eos_token_id,
                do_sample=True
            )

        output_text = tokenizer.decode(output[0], skip_special_tokens=True)
        answer = output_text.split("A:")[-1].strip()

        # ✨ Split answer into smaller paragraphs or chunks
        # First try paragraph-level split
        paragraphs = [para.strip() for para in answer.split('\n') if para.strip()]

        if len(paragraphs) < 2:
            # Fallback to sentence grouping if only one big paragraph
            sentences = re.split(r'(?<=[.?!])\s+', answer)
            paragraphs = [' '.join(sentences[i:i+2]) for i in range(0, len(sentences), 2)]

        return jsonify({"answer": paragraphs})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# Run server
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
