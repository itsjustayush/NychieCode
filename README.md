# NychieCode — Lightweight Local Coding & Review Model

Dedicated small coding model for **Project Nychie** (`nychie-reviewer` + `NychieAgent`), targeting `Qwen/Qwen2.5-Coder-0.5B-Instruct` quantized to **Q4_K_M GGUF** (~350–400 MB) for offline execution on the Lenovo Tab 7 Essential (`1 GB RAM`) and desktop companion workflows.

## Architecture & Role
- **Deterministic First**: Tree-sitter AST parsing, secret scanning, and injection rules run deterministically in `nychie-reviewer`.
- **NychieCode LLM**: Synthesizes concise code-review explanations, patch suggestions, and small Kotlin/Go/Python completions.
- **Kaggle Training Pipeline**: `kaggle_train/train_nychiecode.py` fine-tunes `Qwen/Qwen2.5-Coder-0.5B-Instruct` with LoRA on instruction-following coding datasets (`iamtarun/python_code_instructions_18k_alpaca` / `sahil2801/CodeAlpaca-20k`).
