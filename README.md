# Multilingual News Classification & Headline Generation (Nigerian Languages)

[![Kaggle](https://img.shields.io/badge/Kaggle-Notebook-20BEFF?style=flat&logo=kaggle)](https://www.kaggle.com/code/umarsulyman/umar-sulyman-dsn-llm-track)
[![Model](https://img.shields.io/badge/Model-Qwen2.5--0.5B--Instruct-blueviolet)](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
[![Method](https://img.shields.io/badge/Fine--Tuning-PEFT%20%2F%20LoRA-orange)](#)
[![Leaderboard](https://img.shields.io/badge/Leaderboard%20Score-0.41188%20(Rank%2034)-brightgreen)](#)

## 1. Problem Statement
Low-resource African languages are heavily underrepresented in modern Large Language Models (LLMs). For the **Data Science Nigeria (DSN) Bootcamp Hackathon 2026 (LLM/Agent Track)**, the objective was to build a single, lightweight multilingual NLP pipeline capable of understanding and generating news content in four Nigerian languages: **Hausa (`hau`)**, **Igbo (`ibo`)**, **Yoruba (`yor`)**, and **Nigerian Pidgin (`pcm`)**.

### Strict Constraints
* **Model Size:** Strictly under 1 Billion parameters (sub-1B).
* **Hardware:** Free-tier cloud compute (1x NVIDIA Tesla T4 GPU with 15GB VRAM).
* **Dual-Task Requirement:** One model had to perform two distinct tasks for every test article:
  1. **Task A (Topic Classification):** Categorize the article into one of 7 strict labels (`business`, `health`, `politics`, `religion`, `sports`, `entertainment`, `technology`).
  2. **Task B (Headline Generation):** Generate a concise, fluent headline in the article's native language.

---

## 2. Solution Architecture & Implementation

To maximize multilingual capability under the 1B parameter cap, I selected **`Qwen/Qwen2.5-0.5B-Instruct`** (~496M parameters) due to its strong base tokenizer and instruction-following architecture.

### Key Pipeline Stages
1. **Stratified Data Splitting:** Because the competition bundled validation data into `train.csv`, I used stratified splitting by language (`lang`) to carve out a balanced 10% local validation set.
2. **Multi-Task Prompt Engineering:** I formatted every training article into two separate conversational prompts using Qwen's chat template (`<|im_start|>user ... <|im_end|>`), teaching the model to switch dynamically between classification and summarization.
3. **Parameter-Efficient Fine-Tuning (PEFT / LoRA):** Full fine-tuning would immediately crash a 15GB GPU. Instead, I froze the base model weights in `FP16` and injected Low-Rank Adapters ($r=16$, $\alpha=32$) into the attention projection layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`). This reduced trainable parameters to **~0.43%** of the model.
4. **Resilient Inference Pipeline:** During test-set generation (1,743 articles $\times$ 2 tasks = 3,486 rows), I built post-processing failsafes to snap any classification hallucinations to valid categories and prevent empty headline outputs.

---

## 3. Engineering Obstacles & How I Solved Them

Building an LLM pipeline on free cloud hardware rarely works on the first try. Below are the major real-world blockers I encountered and how I debugged them:

### Obstacle 1: Dependency Hell & C-Header Binary Crashes
* **The Problem:** Installing newer PEFT/TRL libraries conflicted with Kaggle's pre-installed `torchao` and silently downgraded `numpy`. This triggered a fatal `ValueError: numpy.dtype size changed, may indicate binary incompatibility` whenever `pandas` was imported.
* **The Fix:** I traced the conflict to `torchao` and unnecessary `trl` dependencies. By explicitly uninstalling `torchao` (`!pip uninstall -y torchao`) and pinning only the exact required libraries (`peft==0.11.1`, `datasets`, `rouge_score`, `bert_score`) without touching `numpy` or `pandas`, I stabilized the environment completely.

### Obstacle 2: Mixed-Precision Gradient Crash (`FP16 Unscale`)
* **The Problem:** Loading the base model in `FP16` saved memory, but PyTorch's `Trainer` crashed during backpropagation with `ValueError: Attempting to unscale FP16 gradients`.
* **The Fix:** I wrote a custom parameter-casting loop after attaching the LoRA adapters to keep the frozen base model in `FP16` while casting **only** the trainable LoRA adapter weights to `FP32`. This satisfied the optimizer's precision requirements without increasing VRAM usage.

### Obstacle 3: CUDA Out of Memory (OOM)
* **The Problem:** Long news articles quickly exceeded the Tesla T4's 15GB VRAM limit during training.
* **The Fix:** I combined four memory-optimization techniques:
  * Disabled KV-caching during training (`model.config.use_cache = False`).
  * Truncated input articles to 800 characters and `max_length=256` tokens.
  * Reduced `per_device_train_batch_size` to `2`.
  * Set `gradient_accumulation_steps=8` to maintain a stable effective batch size of `16`.

---

## 4. Results & Performance

| Submission | Approach | Public Leaderboard Score | Rank |
| :--- | :--- | :---: | :---: |
| Baseline | `sample_submission.csv` | `0.09427` | - |
| **Final Model** | **Qwen2.5-0.5B + LoRA (1 Epoch)** | **`0.41188`** | **34** |

* **Zero-Shot vs. Fine-Tuned:** Out of the box, the 0.5B base model struggled heavily with instruction adherence, often outputting English templates or ignoring the 7-category constraint. Just 1 epoch of LoRA fine-tuning produced a **>4x improvement** over the competition baseline.
* **Language Insights:** Topic classification (Task A) converged much faster than headline generation (Task B), as generating fluent syntax in low-resource token spaces (especially Nigerian Pidgin and Igbo) is significantly harder for a sub-1B model.

---

## 5. What I Learned & Future Improvements
* **Environment Management Matters:** In ML engineering, debugging dependency trees and binary mismatches is just as critical as tuning hyperparameters.
* **Compute-Efficient AI:** You do not need enterprise A100 GPUs to adapt LLMs for local African languages; combining `FP16` base weights, `FP32` LoRA adapters, and gradient accumulation makes fine-tuning accessible on free hardware.
* **Next Steps:** Increasing training from 1 epoch to 3 epochs, experimenting with `QLoRA` (4-bit quantization) to allow longer context windows (`max_length=512`), and evaluating language-specific data augmentation for Pidgin and Igbo.

---

## 6. How to Reproduce
1. Open the public [Kaggle Notebook](https://www.kaggle.com/code/umarsulyman/umar-sulyman-dsn-llm-track).
2. Ensure the accelerator is set to **GPU T4 x2** and Internet is enabled.
3. Run all cells sequentially to install dependencies, fine-tune the LoRA adapters, and generate `submission.csv` (3,486 rows). 