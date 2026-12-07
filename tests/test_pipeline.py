"""End-to-end integration tests for tokenizer, PyGPT model, CPU training, generation, and evaluation."""

from __future__ import annotations

from pathlib import Path

import torch

from src.config import get_smoke_config
from src.data import prepare_dataset
from src.evaluate import evaluate_checkpoint
from src.generate import PySLMGenerator
from src.model import PyGPT
from src.tokenizer import prepare_tokenized_data
from src.train import train_model


def _make_tmp_smoke_cfg(tmp_path: Path):
    cfg = get_smoke_config()
    cfg.paths.project_root = str(tmp_path)
    cfg.paths.data_raw_dir = str(tmp_path / "data" / "raw")
    cfg.paths.data_processed_dir = str(tmp_path / "data" / "processed")
    cfg.paths.tokenizer_dir = str(tmp_path / "data" / "tokenizer")
    cfg.paths.checkpoints_dir = str(tmp_path / "checkpoints")
    cfg.paths.logs_dir = str(tmp_path / "logs")
    cfg.paths.reports_dir = str(tmp_path / "reports")
    cfg.paths.figures_dir = str(tmp_path / "reports" / "figures")
    cfg.train.max_steps = 8
    cfg.train.eval_interval = 4
    cfg.train.eval_batches = 2
    cfg.train.checkpoint_interval = 4
    cfg.train.sample_interval = 4
    cfg.train.log_interval = 4
    return cfg


def test_pygpt_forward_and_generate_shapes() -> None:
    cfg = get_smoke_config()
    model = PyGPT(cfg.model)
    idx = torch.randint(0, cfg.model.vocab_size, (2, 16))
    targets = torch.randint(0, cfg.model.vocab_size, (2, 16))
    mask = torch.ones_like(targets, dtype=torch.uint8)

    logits, loss = model(idx, targets=targets, loss_mask=mask)
    assert logits.shape == (2, 16, cfg.model.vocab_size)
    assert loss is not None and torch.isfinite(loss)

    out = model.generate(idx[:, :8], max_new_tokens=5, temperature=0.3, top_k=10)
    assert out.shape == (2, 13)


def test_end_to_end_smoke_pipeline(tmp_path: Path) -> None:
    cfg = _make_tmp_smoke_cfg(tmp_path)
    data_stats = prepare_dataset(cfg, force=True)
    assert data_stats["train_count"] == 300

    tok_stats = prepare_tokenized_data(cfg, force=True)
    assert tok_stats["vocab_size"] > 10

    train_summary = train_model(cfg)
    best_ckpt = Path(train_summary["best_checkpoint"])
    assert best_ckpt.exists()

    gen = PySLMGenerator.from_checkpoint(best_ckpt)
    py_res = gen.generate_response(
        "Write a Python function to add two numbers.", max_new_tokens=24
    )
    assert py_res.allowed is True
    assert py_res.intent == "python_code"

    refusal_res = gen.generate_response("Write a story about a magic cat.")
    assert refusal_res.allowed is False
    assert refusal_res.intent == "off_topic"
    assert "Python-only" in refusal_res.response

    eval_summary = evaluate_checkpoint(best_ckpt)
    assert eval_summary["domain_guard"]["accuracy"] == 1.0
    assert Path(eval_summary["figures"]["model_comparison"]).exists()
