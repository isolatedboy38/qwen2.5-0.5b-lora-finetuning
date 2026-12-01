# Fine-tuning Qwen2.5-0.5B with LoRA for medical triage answers

This notebook fine-tunes **Qwen2.5-0.5B-Instruct** with **LoRA** adapters so it gives short triage-style answers to health questions: what the symptoms probably mean, what to do now, and when to see a doctor.

It runs on a free Google Colab **T4 GPU**.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/isolatedboy38/qwen2.5-0.5b-lora-finetuning/blob/main/qwen2.5_0.5B_lora_finetuning.ipynb)

## What it does

1. **Checks the GPU** and confirms CUDA is available.
2. **Loads the data**: chat-format JSONL (`system` / `user` / `assistant` messages). There are 124 training rows and 15 validation rows.
3. **Adds LoRA adapters** with PEFT to every attention and MLP projection (`q/k/v/o_proj`, `gate/up/down_proj`). The settings are r=16, alpha=32 and dropout=0.05.
   - It trains only **8.8M of 503M parameters (1.75%)**. The base weights stay frozen.
4. **Trains with a plain PyTorch loop**, without the HF Trainer:
   - fp16 autocast with a gradient scaler
   - gradient accumulation of 4, so the effective batch size is 8
   - AdamW with a learning rate of 2e-4, for 3 epochs
   - padding tokens are masked out of the loss (`-100`)
5. **Saves only the adapter weights**, a few MB instead of the full model.
6. **Compares the base model and the fine-tuned model** on the same prompts. It switches the adapter off and on in the same loaded model.

## Results

| Epoch | Train loss | Val loss |
|------:|-----------:|---------:|
| 1 | 1.885 | 1.338 |
| 2 | 1.171 | **1.268** |
| 3 | 0.904 | 1.310 |

Validation loss is lowest after epoch 2. In epoch 3 the training loss keeps falling while the validation loss rises. That is the start of overfitting, which is expected with only 124 examples. 2 epochs, or early stopping, would be the better choice.

**Example prompt:** *"I have had a mild sore throat and runny nose for two days without fever."*

- **Base model:** a long, generic list that brings up fever even though the prompt says there is none, and the answer gets cut off.
- **Fine-tuned model:** *"This sounds like common cold symptoms, which usually improve on their own in 7-10 days. Rest, drink plenty of fluids… See a doctor if…"* It is short, practical and includes clear warning signs.

## Run it yourself

1. Click **Open in Colab** above.
2. Choose Runtime → Change runtime type → **T4 GPU**.
3. Upload your own `train.jsonl` and `val.jsonl`. Each line should look like this:
   ```json
   {"messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
   ```
4. Click Run all.

## Stack

PyTorch · Hugging Face Transformers · PEFT (LoRA) · Datasets · Google Colab (T4)

> This is a learning project and not a medical device. The model's answers are not medical advice.
