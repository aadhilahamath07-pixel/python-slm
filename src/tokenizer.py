"""Tokenizer and memory-mapped binary token storage for PySLM.

Supports two modes:
- 'bpe': Byte-level BPE via Hugging Face `tokenizers` (default, ideal for Python syntax + Q&A)
- 'char': Character-level vocabulary built directly from the training corpus

Produces memory-mapped uint16 token arrays (`train.bin`, `val.bin`, `test.bin`)
and corresponding prompt-mask arrays (`*_mask.bin`) so loss can optionally focus on
response tokens while staying within strict 8 GB RAM limits.
"""

from __future__ import annotations

import argparse
import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from src.config import (
    CODE_END_TOKEN,
    CODE_START_TOKEN,
    PROMPT_TOKEN,
    RESPONSE_TOKEN,
    ProjectConfig,
    TokenizerConfig,
    get_config,
)
from src.data import get_processed_dir, load_jsonl_split


class BaseTokenizer(ABC):
    """Unified tokenizer interface for char and BPE implementations."""

    pad_token: str = "<pad>"
    unk_token: str = "<unk>"
    bos_token: str = "<bos>"
    eos_token: str = "<eos>"

    @property
    @abstractmethod
    def vocab_size(self) -> int:
        raise NotImplementedError

    @property
    @abstractmethod
    def pad_id(self) -> int:
        raise NotImplementedError

    @property
    @abstractmethod
    def unk_id(self) -> int:
        raise NotImplementedError

    @property
    @abstractmethod
    def bos_id(self) -> int:
        raise NotImplementedError

    @property
    @abstractmethod
    def eos_id(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def token_to_id(self, token: str) -> Optional[int]:
        raise NotImplementedError

    @abstractmethod
    def encode(self, text: str) -> list[int]:
        raise NotImplementedError

    @abstractmethod
    def decode(self, ids: Iterable[int], skip_special_tokens: bool = True) -> str:
        raise NotImplementedError

    @abstractmethod
    def save(self, out_dir: Path) -> Path:
        raise NotImplementedError


class CharTokenizer(BaseTokenizer):
    """Deterministic character-level tokenizer with special token support."""

    def __init__(self, stoi: dict[str, int], special_tokens: list[str]) -> None:
        self.stoi = dict(stoi)
        self.itos = {idx: tok for tok, idx in self.stoi.items()}
        self.special_tokens = list(special_tokens)
        self._special_set = set(self.special_tokens)
        # Sort special tokens longest-first for greedy tokenization
        self._sorted_specials = sorted(self.special_tokens, key=len, reverse=True)

    @classmethod
    def fit(cls, texts: Iterable[str], cfg: TokenizerConfig) -> "CharTokenizer":
        stoi: dict[str, int] = {}
        for tok in cfg.special_tokens:
            if tok not in stoi:
                stoi[tok] = len(stoi)

        chars: set[str] = set()
        for text in texts:
            cleaned = text
            for sp in cfg.special_tokens:
                cleaned = cleaned.replace(sp, "")
            chars.update(cleaned)

        for ch in sorted(chars):
            if ch not in stoi:
                stoi[ch] = len(stoi)
        return cls(stoi=stoi, special_tokens=cfg.special_tokens)

    @property
    def vocab_size(self) -> int:
        return len(self.stoi)

    @property
    def pad_id(self) -> int:
        return self.stoi[self.pad_token]

    @property
    def unk_id(self) -> int:
        return self.stoi[self.unk_token]

    @property
    def bos_id(self) -> int:
        return self.stoi[self.bos_token]

    @property
    def eos_id(self) -> int:
        return self.stoi[self.eos_token]

    def token_to_id(self, token: str) -> Optional[int]:
        return self.stoi.get(token)

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        i = 0
        n = len(text)
        unk = self.unk_id
        while i < n:
            matched = None
            for sp in self._sorted_specials:
                if text.startswith(sp, i):
                    matched = sp
                    break
            if matched is not None:
                ids.append(self.stoi[matched])
                i += len(matched)
            else:
                ids.append(self.stoi.get(text[i], unk))
                i += 1
        return ids

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = True) -> str:
        pieces: list[str] = []
        for idx in ids:
            tok = self.itos.get(int(idx), "")
            if skip_special_tokens and tok in self._special_set:
                continue
            pieces.append(tok)
        return "".join(pieces)

    def save(self, out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / "char_tokenizer.json"
        payload = {
            "mode": "char",
            "special_tokens": self.special_tokens,
            "stoi": self.stoi,
        }
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> "CharTokenizer":
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(stoi=raw["stoi"], special_tokens=raw["special_tokens"])


class BPETokenizer(BaseTokenizer):
    """Byte-level BPE tokenizer backed by Hugging Face `tokenizers`."""

    def __init__(self, hf_tokenizer: object, special_tokens: list[str]) -> None:
        self._tok = hf_tokenizer
        self.special_tokens = list(special_tokens)
        self._special_ids = {
            tid
            for sp in self.special_tokens
            if (tid := self._tok.token_to_id(sp)) is not None  # type: ignore[attr-defined]
        }

    @classmethod
    def fit(cls, texts: Iterable[str], cfg: TokenizerConfig) -> "BPETokenizer":
        try:
            from tokenizers import Tokenizer
            from tokenizers.decoders import ByteLevel as ByteLevelDecoder
            from tokenizers.models import BPE
            from tokenizers.pre_tokenizers import ByteLevel
            from tokenizers.trainers import BpeTrainer
        except ImportError as exc:
            raise RuntimeError(
                "The 'tokenizers' package is required for BPE mode."
            ) from exc

        tok = Tokenizer(BPE(unk_token=cfg.unk_token))
        tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
        tok.decoder = ByteLevelDecoder()

        target_vocab = cfg.vocab_size if cfg.vocab_size > 0 else 4_096
        trainer = BpeTrainer(
            vocab_size=target_vocab,
            min_frequency=cfg.min_frequency,
            special_tokens=list(cfg.special_tokens),
            initial_alphabet=ByteLevel.alphabet(),
        )
        tok.train_from_iterator(texts, trainer=trainer)
        return cls(hf_tokenizer=tok, special_tokens=cfg.special_tokens)

    @property
    def vocab_size(self) -> int:
        return int(self._tok.get_vocab_size())  # type: ignore[attr-defined]

    @property
    def pad_id(self) -> int:
        tid = self.token_to_id(self.pad_token)
        return tid if tid is not None else 0

    @property
    def unk_id(self) -> int:
        tid = self.token_to_id(self.unk_token)
        return tid if tid is not None else 1

    @property
    def bos_id(self) -> int:
        tid = self.token_to_id(self.bos_token)
        return tid if tid is not None else 2

    @property
    def eos_id(self) -> int:
        tid = self.token_to_id(self.eos_token)
        return tid if tid is not None else 3

    def token_to_id(self, token: str) -> Optional[int]:
        return self._tok.token_to_id(token)  # type: ignore[attr-defined]

    def encode(self, text: str) -> list[int]:
        return list(self._tok.encode(text).ids)  # type: ignore[attr-defined]

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = True) -> str:
        id_list = [int(i) for i in ids]
        if skip_special_tokens:
            id_list = [i for i in id_list if i not in self._special_ids]
        return str(self._tok.decode(id_list, skip_special_tokens=skip_special_tokens))  # type: ignore[attr-defined]

    def save(self, out_dir: Path) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        tok_path = out_dir / "bpe_tokenizer.json"
        self._tok.save(str(tok_path))  # type: ignore[attr-defined]
        meta_path = out_dir / "tokenizer_meta.json"
        meta_path.write_text(
            json.dumps(
                {
                    "mode": "bpe",
                    "vocab_size": self.vocab_size,
                    "special_tokens": self.special_tokens,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return tok_path

    @classmethod
    def load(cls, path: Path, special_tokens: Optional[list[str]] = None) -> "BPETokenizer":
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(path))
        meta_path = path.parent / "tokenizer_meta.json"
        if special_tokens is None and meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            special_tokens = meta.get("special_tokens")
        if special_tokens is None:
            special_tokens = [
                "<pad>",
                "<unk>",
                "<bos>",
                "<eos>",
                PROMPT_TOKEN,
                RESPONSE_TOKEN,
                CODE_START_TOKEN,
                CODE_END_TOKEN,
            ]
        return cls(hf_tokenizer=tok, special_tokens=special_tokens)


def train_tokenizer(texts: Iterable[str], cfg: TokenizerConfig) -> BaseTokenizer:
    """Train either a CharTokenizer or BPETokenizer according to TokenizerConfig."""
    if cfg.mode == "char":
        return CharTokenizer.fit(texts, cfg)
    if cfg.mode == "bpe":
        return BPETokenizer.fit(texts, cfg)
    raise ValueError(f"Unsupported tokenizer mode: '{cfg.mode}'")


def get_tokenizer_dir(cfg: ProjectConfig) -> Path:
    """Return the preset-and-mode-specific tokenizer directory."""
    return Path(cfg.paths.tokenizer_dir) / f"{cfg.data.subset_preset}_{cfg.tokenizer.mode}"


def load_tokenizer(cfg: ProjectConfig) -> BaseTokenizer:
    """Load the saved tokenizer matching ProjectConfig."""
    tok_dir = get_tokenizer_dir(cfg)
    if cfg.tokenizer.mode == "char":
        return CharTokenizer.load(tok_dir / "char_tokenizer.json")
    return BPETokenizer.load(
        tok_dir / "bpe_tokenizer.json", special_tokens=cfg.tokenizer.special_tokens
    )


def _encode_records_to_memmap(
    records: list[dict[str, str]],
    tokenizer: BaseTokenizer,
    bin_path: Path,
    mask_path: Path,
    offsets_path: Path,
) -> dict[str, int]:
    """Encode prompt/response records into uint16 token, mask, and example-offset arrays."""
    token_ids: list[int] = []
    loss_mask: list[int] = []
    offsets: list[tuple[int, int]] = []
    resp_marker = f"\n{RESPONSE_TOKEN}\n"

    for row in records:
        start = len(token_ids)
        if "prompt" in row and "response" in row:
            prefix = f"<bos>{PROMPT_TOKEN}\n{row['prompt'].strip()}{resp_marker}"
            suffix = f"{row['response'].strip()}<eos>"
            p_ids = tokenizer.encode(prefix)
            r_ids = tokenizer.encode(suffix)
            token_ids.extend(p_ids)
            token_ids.extend(r_ids)
            loss_mask.extend([0] * len(p_ids))
            loss_mask.extend([1] * len(r_ids))
        else:
            ids = tokenizer.encode(row["text"])
            token_ids.extend(ids)
            loss_mask.extend([1] * len(ids))
        offsets.append((start, len(token_ids) - start))

    bin_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.array(token_ids, dtype=np.uint16)
    mask_arr = np.array(loss_mask, dtype=np.uint8)
    offsets_arr = np.array(offsets, dtype=np.int64)

    mm = np.memmap(bin_path, dtype=np.uint16, mode="w+", shape=arr.shape)
    mm[:] = arr
    mm.flush()
    del mm

    mm_mask = np.memmap(mask_path, dtype=np.uint8, mode="w+", shape=mask_arr.shape)
    mm_mask[:] = mask_arr
    mm_mask.flush()
    del mm_mask

    np.save(offsets_path, offsets_arr)

    return {
        "num_examples": len(records),
        "num_tokens": int(arr.size),
        "num_response_tokens": int(mask_arr.sum()),
    }


def prepare_tokenized_data(cfg: ProjectConfig, force: bool = False) -> dict[str, object]:
    """Fit tokenizer on train split and encode train/val/test into memory-mapped .bin files."""
    processed_dir = get_processed_dir(cfg)
    tok_dir = get_tokenizer_dir(cfg)
    tok_dir.mkdir(parents=True, exist_ok=True)
    stats_path = tok_dir / "token_stats.json"

    if (
        not force
        and stats_path.exists()
        and (tok_dir / "train.bin").exists()
        and (tok_dir / "val.bin").exists()
        and (tok_dir / "test.bin").exists()
        and (tok_dir / "train_offsets.npy").exists()
        and (tok_dir / "val_offsets.npy").exists()
        and (tok_dir / "test_offsets.npy").exists()
    ):
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        cfg.model.vocab_size = int(stats["vocab_size"])
        return stats

    train_records = load_jsonl_split(processed_dir / "train.jsonl")
    val_records = load_jsonl_split(processed_dir / "val.jsonl")
    test_records = load_jsonl_split(processed_dir / "test.jsonl")

    tokenizer = train_tokenizer((r["text"] for r in train_records), cfg.tokenizer)
    tokenizer.save(tok_dir)
    cfg.model.vocab_size = tokenizer.vocab_size

    train_stats = _encode_records_to_memmap(
        train_records,
        tokenizer,
        tok_dir / "train.bin",
        tok_dir / "train_mask.bin",
        tok_dir / "train_offsets.npy",
    )
    val_stats = _encode_records_to_memmap(
        val_records,
        tokenizer,
        tok_dir / "val.bin",
        tok_dir / "val_mask.bin",
        tok_dir / "val_offsets.npy",
    )
    test_stats = _encode_records_to_memmap(
        test_records,
        tokenizer,
        tok_dir / "test.bin",
        tok_dir / "test_mask.bin",
        tok_dir / "test_offsets.npy",
    )

    stats = {
        "mode": cfg.tokenizer.mode,
        "vocab_size": tokenizer.vocab_size,
        "tokenizer_dir": str(tok_dir),
        "train": train_stats,
        "val": val_stats,
        "test": test_stats,
    }
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit PySLM tokenizer and write memory-mapped token IDs."
    )
    parser.add_argument(
        "--preset",
        choices=["smoke", "v1", "v2"],
        default="v2",
        help="Configuration preset ('smoke', 'v1', or 'v2').",
    )
    parser.add_argument(
        "--data-preset",
        choices=["smoke", "small", "medium", "full"],
        default=None,
        help="Override dataset subset preset.",
    )
    parser.add_argument("--force", action="store_true", help="Rebuild tokenizer and bins.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = get_config(args.preset)
    if args.data_preset is not None:
        cfg.data.apply_preset(args.data_preset)
    stats = prepare_tokenized_data(cfg, force=args.force)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
