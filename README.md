# PySLM: CPU-Trained Python-Only Small Language Model

**PySLM** is a from-scratch GPT-style decoder-only Transformer (`PyGPT`) built in PyTorch and trained strictly on CPU for **Python code generation** and **Python programming Q&A only**. Non-Python requests—such as story generation, general trivia, or code generation in other programming languages—are rejected by both the training corpus and the runtime Python-only domain guard.

---

## Core Capabilities

- **Python Code Generation:** Generates Python functions and snippets (e.g., adding two numbers, prime checking, sorting, binary search, OOP classes, decorators, generators, exception handling, standard library usage) with automatic `ast.parse` syntax checking.
- **Python Q&A:** Answers questions about Python syntax, data types (`list` vs `tuple`, `dict`, `set`), `==` vs `is`, `*args`/`**kwargs`, GIL, `venv`, PEP 8, and common exceptions (`KeyError`, `TypeError`, `IndentationError`, etc.).
- **Strict Python-Only Guard (`src/guard.py`):** Blocks story generation (`"Write a story..."`, `"Once upon a time..."`), non-Python programming languages (`Java`, `C++`, `JavaScript`, `HTML`, etc.), and off-topic general chat before generation.
- **CPU-Safe on 8 GB Windows Laptops:** Enforces `device="cpu"`, `use_amp=False`, `num_workers=0`, memory-mapped `uint16` token arrays, gradient accumulation, and resumable checkpoints.

---

## Project Structure

```text
project-slm/
├── data/
│   ├── raw/
│   ├── processed/       # JSONL train/val/test Python splits
│   └── tokenizer/       # Fitted BPE/char tokenizers & memory-mapped .bin files
├── checkpoints/         # Resumable best.pt & latest.pt checkpoints
├── logs/                # JSONL training metrics
├── reports/
│   └── figures/         # Loss & evaluation comparison plots
├── src/
│   ├── __init__.py
│   ├── config.py        # Hardware-safe presets (smoke, v1, v2)
│   ├── guard.py         # Python-only domain guard, AST validator, safe snippet runner
│   ├── python_corpus.py # Curated & parameterized Python code/Q&A/refusal corpus
│   ├── data.py          # Dataset builder, deduplication, & HF Python streaming
│   ├── tokenizer.py     # BPE (default) & Char tokenizers + uint16 memmap writer
│   ├── model.py         # PyGPT Transformer (RoPE/learned pos, weight tying, sampling)
│   ├── train.py         # CPU training loop with gradient accumulation & early stopping
│   ├── generate.py      # Guarded CLI & programmatic inference
│   ├── evaluate.py      # Perplexity, Bigram baseline, guard accuracy, syntax rate, plots
│   └── app.py           # Interactive Streamlit Python-only assistant UI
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

### 2. Prepare Python Dataset & Tokenizer

Offline curated Python dataset (or pass `--source hybrid` to also stream Hugging Face Python instructions):

```powershell
python -m src.data --preset small --force
python -m src.tokenizer --preset v2 --data-preset small --force
```

### 3. Train PySLM on CPU

```powershell
python -m src.train --preset v2 --data-preset small
```

### 4. Evaluate & Plot Results

```powershell
python -m src.evaluate
```

### 5. Generate Python Code / Answer Python Questions

Single prompt:

```powershell
python -m src.generate --prompt "Write a Python function to add two numbers."
```

Interactive chat mode:

```powershell
python -m src.generate --chat
```

Streamlit Web UI:

```powershell
streamlit run src/app.py
```
