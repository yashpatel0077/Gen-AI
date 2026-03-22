from flask import Flask, request, jsonify
from flask_cors import CORS
from transformers import GPT2TokenizerFast, GPTNeoForCausalLM
import torch

app = Flask(__name__)
CORS(app)  

# --- Load fine-tuned model ---
model_dir = "./vidhya_model" 

try:
    tokenizer = GPT2TokenizerFast.from_pretrained(model_dir)
    model = GPTNeoForCausalLM.from_pretrained(model_dir)
    model.eval()

    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device("cpu")

    model.to(device)
    torch.set_default_device("cpu")
    print("✅ Model loaded successfully.")
    print(f"Using device: {device}")
except Exception as e:
    print(f"❌ Failed to load model: {e}")
    exit()

# --- API endpoint ---
@app.route("/api/ask", methods=["POST"])
def ask():
    try:
        data = request.get_json()
        question = data.get("question", "").strip()

        if not question:
            return jsonify({"error": "Question is empty."}), 400

        input_text = f"Q: {question}\nA:"
        input_ids = tokenizer.encode(input_text, return_tensors="pt").to(device)

        with torch.no_grad():
            output = model.generate(
                input_ids,
                max_length=1028,
                top_p=0.95,
                top_k=50,
                temperature=0.7,
                no_repeat_ngram_size=2,
                pad_token_id=tokenizer.eos_token_id,
                do_sample=True
            )

        output_text = tokenizer.decode(output[0], skip_special_tokens=True)
        answer = output_text.split("A:")[-1].strip()

        return jsonify({"answer": answer})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# --- Main ---
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
