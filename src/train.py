"""CPU-safe training loop, checkpointing, and logging for PySLM."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from src.config import PROMPT_TOKEN, RESPONSE_TOKEN, ProjectConfig, get_config
from src.model import PyGPT
from src.tokenizer import BaseTokenizer, get_tokenizer_dir, load_tokenizer


def set_seed(seed: int) -> None:
    """Set deterministic RNG seeds for Python, NumPy, and PyTorch CPU."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_batch(
    tokens: np.memmap,
    masks: Optional[np.memmap],
    batch_size: int,
    block_size: int,
    rng: torch.Generator,
    offsets: Optional[np.ndarray] = None,
    pad_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Sample an example-aligned padded batch (preferred) or random token windows."""
    if offsets is not None and len(offsets) > 0:
        chosen = torch.randint(0, len(offsets), (batch_size,), generator=rng).tolist()
        seqs_x: list[np.ndarray] = []
        seqs_y: list[np.ndarray] = []
        seqs_m: list[np.ndarray] = []
        max_len = 1

        for idx in chosen:
            start, length = int(offsets[idx, 0]), int(offsets[idx, 1])
            cap = min(length, block_size + 1)
            if cap < 2:
                continue
            seg = tokens[start : start + cap].astype(np.int64)
            seqs_x.append(seg[:-1])
            seqs_y.append(seg[1:])
            if masks is not None:
                seqs_m.append(masks[start + 1 : start + cap].astype(np.uint8))
            else:
                seqs_m.append(np.ones(cap - 1, dtype=np.uint8))
            max_len = max(max_len, cap - 1)

        x = torch.full((len(seqs_x), max_len), pad_id, dtype=torch.long)
        y = torch.full((len(seqs_y), max_len), pad_id, dtype=torch.long)
        m = torch.zeros((len(seqs_x), max_len), dtype=torch.uint8)
        for row_i, (sx, sy, sm) in enumerate(zip(seqs_x, seqs_y, seqs_m)):
            L = len(sx)
            x[row_i, :L] = torch.from_numpy(sx)
            y[row_i, :L] = torch.from_numpy(sy)
            m[row_i, :L] = torch.from_numpy(sm)
        return x, y, m

    max_start = len(tokens) - block_size - 1
    if max_start <= 0:
        raise ValueError(
            f"Token split length ({len(tokens)}) must exceed block_size + 1 ({block_size + 1})."
        )
    starts = torch.randint(0, max_start, (batch_size,), generator=rng)
    x_list = [torch.from_numpy(tokens[i : i + block_size].astype(np.int64)) for i in starts]
    y_list = [
        torch.from_numpy(tokens[i + 1 : i + 1 + block_size].astype(np.int64))
        for i in starts
    ]
    x = torch.stack(x_list)
    y = torch.stack(y_list)
    if masks is None:
        return x, y, None
    m_list = [
        torch.from_numpy(masks[i + 1 : i + 1 + block_size].astype(np.uint8))
        for i in starts
    ]
    return x, y, torch.stack(m_list)


def get_lr(step: int, warmup_steps: int, max_steps: int, max_lr: float, min_lr: float) -> float:
    """Linear warmup followed by cosine decay down to min_lr."""
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


@torch.no_grad()
def estimate_split_loss(
    model: PyGPT,
    tokens: np.memmap,
    masks: Optional[np.memmap],
    batch_size: int,
    block_size: int,
    eval_batches: int,
    seed: int = 1234,
    offsets: Optional[np.ndarray] = None,
    pad_id: int = 0,
) -> float:
    """Evaluate average cross-entropy loss across eval_batches."""
    was_training = model.training
    model.eval()
    rng = torch.Generator().manual_seed(seed)
    losses: list[float] = []
    try:
        for _ in range(eval_batches):
            x, y, m = get_batch(
                tokens,
                masks,
                batch_size,
                block_size,
                rng,
                offsets=offsets,
                pad_id=pad_id,
            )
            _, loss = model(x, targets=y, loss_mask=m)
            if loss is not None:
                losses.append(float(loss.item()))
    finally:
        if was_training:
            model.train()
    return float(sum(losses) / max(1, len(losses)))


def save_checkpoint(
    path: Path,
    model: PyGPT,
    optimizer: torch.optim.Optimizer,
    step: int,
    best_val_loss: float,
    cfg: ProjectConfig,
) -> Path:
    """Save a resumable CPU checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "step": step,
            "best_val_loss": best_val_loss,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": cfg.to_dict(),
        },
        path,
    )
    return path


def _sample_python_preview(
    model: PyGPT,
    tokenizer: BaseTokenizer,
    prompt: str = "Write a Python function to add two numbers.",
    max_new_tokens: int = 80,
) -> str:
    """Generate a quick greedy/low-temp Python preview during training."""
    formatted = f"<bos>{PROMPT_TOKEN}\n{prompt}\n{RESPONSE_TOKEN}\n"
    ids = tokenizer.encode(formatted)
    idx = torch.tensor([ids], dtype=torch.long)
    out = model.generate(
        idx,
        max_new_tokens=max_new_tokens,
        temperature=0.2,
        top_k=20,
        stop_token_ids={tokenizer.eos_id},
    )
    new_ids = out[0, len(ids) :].tolist()
    return tokenizer.decode(new_ids, skip_special_tokens=True).strip()


def train_model(cfg: ProjectConfig, resume_path: Optional[Path] = None) -> dict[str, Any]:
    """Run CPU training with gradient accumulation, logging, and checkpointing."""
    cfg.validate()
    cfg.paths.ensure_dirs()
    set_seed(cfg.train.seed)
    torch.set_num_threads(cfg.train.num_threads)

    tok_dir = get_tokenizer_dir(cfg)
    tokenizer = load_tokenizer(cfg)
    cfg.model.vocab_size = tokenizer.vocab_size
    cfg.validate()

    train_tokens = np.memmap(tok_dir / "train.bin", dtype=np.uint16, mode="r")
    val_tokens = np.memmap(tok_dir / "val.bin", dtype=np.uint16, mode="r")
    train_offsets = (
        np.load(tok_dir / "train_offsets.npy")
        if (tok_dir / "train_offsets.npy").exists()
        else None
    )
    val_offsets = (
        np.load(tok_dir / "val_offsets.npy")
        if (tok_dir / "val_offsets.npy").exists()
        else None
    )
    train_masks = (
        np.memmap(tok_dir / "train_mask.bin", dtype=np.uint8, mode="r")
        if cfg.train.mask_prompt_loss and (tok_dir / "train_mask.bin").exists()
        else None
    )
    val_masks = (
        np.memmap(tok_dir / "val_mask.bin", dtype=np.uint8, mode="r")
        if cfg.train.mask_prompt_loss and (tok_dir / "val_mask.bin").exists()
        else None
    )

    model = PyGPT(cfg.model)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.train.learning_rate,
        betas=(cfg.train.beta1, cfg.train.beta2),
        weight_decay=cfg.train.weight_decay,
    )

    start_step = 0
    best_val_loss = float("inf")
    if resume_path is not None and resume_path.exists():
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_step = int(ckpt.get("step", 0))
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))

    ckpt_dir = Path(cfg.paths.checkpoints_dir) / cfg.experiment_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(cfg.paths.logs_dir) / f"{cfg.experiment_name}_metrics.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    rng = torch.Generator().manual_seed(cfg.train.seed + start_step)
    patience_counter = 0
    t0 = time.perf_counter()
    last_train_loss = 0.0
    final_step = start_step

    model.train()
    for step in range(start_step, cfg.train.max_steps):
        final_step = step + 1
        lr = get_lr(
            step,
            cfg.train.warmup_steps,
            cfg.train.max_steps,
            cfg.train.learning_rate,
            cfg.train.min_lr,
        )
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(cfg.train.gradient_accumulation_steps):
            x, y, m = get_batch(
                train_tokens,
                train_masks,
                cfg.train.batch_size,
                cfg.model.block_size,
                rng,
                offsets=train_offsets,
                pad_id=tokenizer.pad_id,
            )
            _, loss = model(x, targets=y, loss_mask=m)
            assert loss is not None
            scaled = loss / cfg.train.gradient_accumulation_steps
            scaled.backward()
            accum_loss += float(loss.item()) / cfg.train.gradient_accumulation_steps

        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
        optimizer.step()
        last_train_loss = accum_loss

        if final_step % cfg.train.log_interval == 0 or final_step == 1:
            elapsed = time.perf_counter() - t0
            entry = {
                "step": final_step,
                "train_loss": round(last_train_loss, 4),
                "lr": round(lr, 6),
                "elapsed_s": round(elapsed, 2),
            }
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry) + "\n")
            print(
                f"step {final_step:>5}/{cfg.train.max_steps} | "
                f"train_loss={last_train_loss:.4f} | lr={lr:.2e} | {elapsed:.1f}s"
            )

        if final_step % cfg.train.eval_interval == 0 or final_step == cfg.train.max_steps:
            val_loss = estimate_split_loss(
                model,
                val_tokens,
                val_masks,
                cfg.train.batch_size,
                cfg.model.block_size,
                cfg.train.eval_batches,
                offsets=val_offsets,
                pad_id=tokenizer.pad_id,
            )
            val_ppl = math.exp(min(20.0, val_loss))
            eval_entry = {
                "step": final_step,
                "train_loss": round(last_train_loss, 4),
                "val_loss": round(val_loss, 4),
                "val_ppl": round(val_ppl, 2),
                "lr": round(lr, 6),
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(eval_entry) + "\n")
            print(
                f"[eval] step={final_step} | val_loss={val_loss:.4f} | val_ppl={val_ppl:.2f}"
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                save_checkpoint(
                    ckpt_dir / "best.pt",
                    model,
                    optimizer,
                    final_step,
                    best_val_loss,
                    cfg,
                )
            else:
                patience_counter += 1

            save_checkpoint(
                ckpt_dir / "latest.pt",
                model,
                optimizer,
                final_step,
                best_val_loss,
                cfg,
            )

            if final_step % cfg.train.sample_interval == 0:
                preview = _sample_python_preview(model, tokenizer)
                print(f"[sample] {preview[:160].replace(chr(10), ' ')}")

            if (
                cfg.train.early_stopping_patience > 0
                and patience_counter >= cfg.train.early_stopping_patience
            ):
                print(f"Early stopping triggered at step {final_step}.")
                break

        elif final_step % cfg.train.checkpoint_interval == 0:
            save_checkpoint(
                ckpt_dir / "latest.pt",
                model,
                optimizer,
                final_step,
                best_val_loss,
                cfg,
            )

    best_path = ckpt_dir / "best.pt"
    if not best_path.exists():
        save_checkpoint(best_path, model, optimizer, final_step, best_val_loss, cfg)

    summary = {
        "experiment_name": cfg.experiment_name,
        "parameters": model.count_parameters(),
        "final_step": final_step,
        "last_train_loss": round(last_train_loss, 4),
        "best_val_loss": round(best_val_loss, 4),
        "best_checkpoint": str(best_path),
        "metrics_log": str(log_path),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    (ckpt_dir / "train_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PySLM on CPU.")
    parser.add_argument(
        "--preset",
        choices=["smoke", "v1", "v2"],
        default="v2",
        help="Model/training configuration preset.",
    )
    parser.add_argument(
        "--data-preset",
        choices=["smoke", "small", "medium", "full"],
        default=None,
        help="Override dataset subset preset.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Override maximum training steps.",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint (.pt) to resume from.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = get_config(args.preset)
    if args.data_preset is not None:
        cfg.data.apply_preset(args.data_preset)
    if args.max_steps is not None:
        cfg.train.max_steps = args.max_steps
    resume = Path(args.resume) if args.resume else None
    summary = train_model(cfg, resume_path=resume)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
