from transformers import AutoModelForCausalLM, AutoTokenizer

# model_name = "EleutherAI/gpt-neo-1.3B" 
# save_path = "./local_gpt_neo_1.3B"


model_name = "deepseek-ai/deepseek-llm-7b-base" 
save_path = "./local_deepseek"


# model_name = "tarunsinghgh6497/Vidhya_heavy" 
# save_path = "./vidhya_model_heavy"


# Download and save model & tokenizer locally
model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True)
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

model.save_pretrained(save_path)
tokenizer.save_pretrained(save_path)

print(f"✅ Model and tokenizer saved to: {save_path}")
