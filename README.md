# Gen AI Project

## Project Overview

This repository contains a local AI/ML codebase for training and using language models (LLMs) focused on programming (Python, Java, JavaScript, etc.). It includes data preprocessing, model downloading, training, and serving utilities.

## Directory Structure

- `data/` - raw JSON data files for various programming language topics.
- `preprocessed_data/` - processed question-answer data files for training.
- `local_gpt_neo_1.3B/`, `local_gptneo_125M/`, `local_deepseek/` - local model checkpoints and tokenizer files.
- `train_model.py`, `test_model.py`, `main_server.py`, `server.py` - model training/testing/inference scripts.
- `dataset.py`, `preprocessed_data.py` - data preparation scripts.

## Setup

1. Python 3.8+ recommended.
2. Create a virtual environment:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```
3. Install dependencies (add your own requirements in `requirements.txt`):
   ```bash
   pip install -r requirements.txt
   ```

## Usage

- Download or place pretrained model files in their respective folders (or use `download_model.py`).
- Preprocess raw data using `preprocessed_data.py`.
- Train with `train_model.py`.
- Evaluate with `test_model.py`.
- Serve your model via `server.py` or `main_server.py`.

## GitHub contribution

- `.gitignore` is updated to skip local models, artifacts, and log files.
- Add code, commit, and push to GitHub as usual.

## Notes

- Ensure large model files are not committed to git; they are ignored via `.gitignore`.
- Customize this file based on your exact dataset and training pipeline details.
