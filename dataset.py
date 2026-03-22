from datasets import load_dataset

# Load the dataset
dataset = load_dataset("tarunsinghgh6497/vidhya_dataset")


print(dataset["train"][0])

# Save locally
dataset.save_to_disk("./vidhya_dataset")
