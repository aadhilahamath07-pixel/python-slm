# PySLM: CPU-Friendly Python-Only Small Language Model

**PySLM** is a Python-only Small Language Model assistant for **Python code generation** and **Python programming Q&A**. It combines:

1. **Pretrained CPU-Safe SLM Backend (`src/qwen_backend.py`, default):** Supports `HuggingFaceTB/SmolLM2-360M-Instruct` (default for 8 GB CPU laptops), `SmolLM2-135M-Instruct`, and `Qwen/Qwen2.5-Coder-0.5B-Instruct` in `bfloat16` to understand arbitrary unseen Python prompts, debugging requests, and multi-turn follow-ups.
2. **From-Scratch `PyGPT` Baseline (`src/model.py`, `2.25M` params):** Custom decoder-only Transformer with BPE + RoPE trained from scratch on CPU (`src/train.py`), paired with optional TF-IDF reference grounding (`src/retriever.py`).
3. **Strict Python-Only Guard (`src/guard.py`):** Rejects story generation, poems, general trivia, and other programming languages (`Java`, `C++`, `JavaScript`, `HTML`, etc.) before generation, validates generated Python via `ast.parse()`, and supports isolated snippet execution (`python -I`).

---

## Project Structure

```text
project-slm/
├── data/
│   ├── raw/
│   ├── processed/       # JSONL train/val/test Python splits
│   └── tokenizer/       # Fitted BPE/char tokenizers & memory-mapped .bin files
├── checkpoints/         # Resumable PyGPT best.pt & latest.pt checkpoints
├── logs/                # JSONL training metrics
├── reports/
│   └── figures/         # Loss & evaluation comparison plots
├── src/
│   ├── __init__.py
│   ├── config.py        # Hardware-safe presets (smoke, v1, v2)
│   ├── guard.py         # Python-only domain guard, AST validator, safe snippet runner
│   ├── qwen_backend.py  # Qwen2.5-Coder CPU backend with Python-only system prompt
│   ├── retriever.py     # Lightweight TF-IDF Python reference fallback
│   ├── python_corpus.py # Curated Python code/Q&A/refusal corpus
│   ├── data.py          # Dataset builder, deduplication, & HF Python streaming
│   ├── tokenizer.py     # BPE & Char tokenizers + uint16 memmap & offsets writer
│   ├── model.py         # PyGPT Transformer (RoPE/learned pos, weight tying, sampling)
│   ├── train.py         # CPU training loop with example-aligned padding
│   ├── generate.py      # Guarded CLI (--backend qwen|pygpt)
│   ├── evaluate.py      # Perplexity, Bigram baseline, Qwen comparison, plots
│   └── app.py           # Streamlit UI (Qwen2.5-Coder + PyGPT selector)
├── tests/
│   ├── test_config.py
│   ├── test_guard.py
│   ├── test_data.py
│   └── test_pipeline.py
├── requirements.txt
└── README.md
```

---

## Quickstart (Windows CPU)

Activate the Python 3.12 virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 1. Run Tests

```powershell
python -m pytest -q
```

### 2. Run Streamlit Web UI (Recommended)

Supports **Qwen2.5-Coder-0.5B-Instruct** (understands any Python prompt) and **From-Scratch PyGPT**:

```powershell
streamlit run src/app.py
```

### 3. CLI Inference

Default (`Qwen2.5-Coder-0.5B-Instruct`):

```powershell
python -m src.generate --prompt "Write a Python function to count word frequency in a sentence."
python -m src.generate --chat
```

From-scratch `PyGPT` baseline:

```powershell
python -m src.generate --backend pygpt --prompt "Write a Python function to add two numbers."
```

### 4. Train & Evaluate the From-Scratch `PyGPT` Model

```powershell
python -m src.data --preset small --force
python -m src.tokenizer --preset v2 --data-preset small --force
python -m src.train --preset v2 --data-preset small
python -m src.evaluate --include-qwen
```
