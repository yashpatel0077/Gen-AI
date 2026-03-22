from huggingface_hub import upload_folder

upload_folder(
    folder_path="vidhya_model_heavy",  # Local folder name
    repo_id="tarunsinghgh6497/Vidhya_heavy",  # Your Hugging Face repo
    repo_type="model"
)
