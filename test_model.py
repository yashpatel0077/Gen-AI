import torch
from transformers import GPT2TokenizerFast, GPTNeoForCausalLM

def load_model(model_dir):
    """
    Load the fine-tuned GPT-Neo model and tokenizer from a directory.
    """
    tokenizer = GPT2TokenizerFast.from_pretrained(model_dir)
    model = GPTNeoForCausalLM.from_pretrained(model_dir)
    model.eval()
    # Ensure pad_token is set for GPT-Neo
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer, model

def generate_answer(tokenizer, model, question, max_length=100):
    """
    Generate an answer from the model given a question.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    input_text = f"Q: {question}\nA:"
    input_ids = tokenizer.encode(input_text, return_tensors="pt").to(device)

    with torch.no_grad():
        output = model.generate(
            input_ids,
            max_length=len(input_ids[0]) + max_length,
            num_return_sequences=1,
            no_repeat_ngram_size=2,
            top_p=0.95,
            top_k=50,
            temperature=0.7,
            pad_token_id=tokenizer.eos_token_id,
            do_sample=True
        )

    output_text = tokenizer.decode(output[0], skip_special_tokens=True)
    answer = output_text.split("A:")[-1].strip()
    return answer

def main():
    model_dir = "./vidhya_model"  # Change path if saved elsewhere

    tokenizer, model = load_model(model_dir)

    print("Model loaded. You can now ask questions.")
    while True:
        question = input("You: ")
        if question.lower() in ["exit", "quit"]:
            break
        answer = generate_answer(tokenizer, model, question)
        print(f"Bot: {answer}\n")

if __name__ == "__main__":
    main()
