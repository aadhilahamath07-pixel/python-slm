"""Tests for PySLM configuration system."""

from __future__ import annotations

import json
from pathlib import Path

from src.config import ProjectConfig, get_config, get_v1_config, get_v2_config


def test_v1_config_defaults_and_limits() -> None:
    cfg = get_v1_config()
    assert cfg.train.device == "cpu"
    assert cfg.train.use_amp is False
    assert cfg.train.num_workers == 0
    assert cfg.model.version == "v1"
    assert cfg.model.block_size == 192
    assert cfg.model.d_model == 128
    assert cfg.model.n_layers == 4
    assert cfg.model.n_heads == 4
    assert cfg.model.estimate_parameters() < 3_500_000
    assert cfg.data.num_train_examples == 3_000
    assert cfg.data.num_val_examples == 350


def test_v2_config_defaults_and_limits() -> None:
    cfg = get_v2_config()
    assert cfg.train.device == "cpu"
    assert cfg.tokenizer.mode == "bpe"
    assert cfg.tokenizer.vocab_size == 4_096
    assert cfg.model.version == "v2"
    assert cfg.model.pos_encoding == "rope"
    assert cfg.model.block_size == 256
    assert cfg.model.d_model == 192
    params = cfg.model.estimate_parameters()
    assert 2_000_000 <= params <= 5_000_000


def test_config_roundtrip_json(tmp_path: Path) -> None:
    cfg = get_config("smoke")
    out_file = tmp_path / "smoke_config.json"
    cfg.save(out_file)
    assert out_file.exists()

    loaded = ProjectConfig.load(out_file)
    assert loaded.experiment_name == cfg.experiment_name
    assert loaded.model.block_size == cfg.model.block_size
    assert loaded.data.num_train_examples == 300
    raw = json.loads(out_file.read_text(encoding="utf-8"))
    assert raw["train"]["device"] == "cpu"
