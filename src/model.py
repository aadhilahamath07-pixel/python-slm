"""PyGPT: From-scratch CPU-friendly decoder-only Transformer for PySLM.

Supports both learned positional embeddings (v1) and Rotary Position Embeddings
(RoPE, v2), weight tying, optional response-masked cross-entropy loss, and
autoregressive decoding with temperature, top-k, top-p, repetition penalty,
and EOS early stopping.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import ModelConfig


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate last-dimension pairs (-x2, x1) for RoPE."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


class RotaryEmbedding(nn.Module):
    """Precomputed Rotary Position Embedding (RoPE) cache."""

    def __init__(self, head_dim: int, max_seq_len: int, base: float = 10_000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE requires an even head_dim, got {head_dim}.")
        inv_freq = 1.0 / (
            base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def rotate_qk(
        self, q: torch.Tensor, k: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply rotary embeddings to q and k of shape (B, n_heads, T, head_dim)."""
        seq_len = q.shape[-2]
        cos = self.cos_cached[:seq_len].unsqueeze(0).unsqueeze(0).to(dtype=q.dtype)
        sin = self.sin_cached[:seq_len].unsqueeze(0).unsqueeze(0).to(dtype=q.dtype)
        q_rot = (q * cos) + (_rotate_half(q) * sin)
        k_rot = (k * cos) + (_rotate_half(k) * sin)
        return q_rot, k_rot


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with optional RoPE."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.dropout = cfg.dropout
        self.qkv_proj = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=cfg.bias)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=cfg.bias)
        self.resid_dropout = nn.Dropout(cfg.dropout)
        self.rope: Optional[RotaryEmbedding] = (
            RotaryEmbedding(self.head_dim, cfg.block_size)
            if cfg.pos_encoding == "rope"
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, d_model = x.shape
        qkv = self.qkv_proj(x)
        q, k, v = qkv.split(d_model, dim=-1)

        q = q.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

        if self.rope is not None:
            q, k = self.rope.rotate_qk(q, k)

        attn_dropout = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=attn_dropout, is_causal=True
        )
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, d_model)
        return self.resid_dropout(self.out_proj(out))


class FeedForward(nn.Module):
    """Position-wise GELU feed-forward network."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.fc1 = nn.Linear(cfg.d_model, cfg.d_ff, bias=cfg.bias)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(cfg.d_ff, cfg.d_model, bias=cfg.bias)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.fc2(self.act(self.fc1(x))))


class TransformerBlock(nn.Module):
    """Pre-LayerNorm decoder Transformer block."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model, bias=cfg.bias)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model, bias=cfg.bias)
        self.mlp = FeedForward(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class PyGPT(nn.Module):
    """Decoder-only Transformer language model built from scratch for Python SLM."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        cfg.validate()
        self.cfg = cfg

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb: Optional[nn.Embedding] = (
            nn.Embedding(cfg.block_size, cfg.d_model)
            if cfg.pos_encoding == "learned"
            else None
        )
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model, bias=cfg.bias)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        if cfg.tie_weights:
            self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)
        # Scale residual output projections per GPT-2 initialization
        resid_std = 0.02 / math.sqrt(2 * cfg.n_layers)
        for name, param in self.named_parameters():
            if name.endswith("out_proj.weight") or name.endswith("fc2.weight"):
                nn.init.normal_(param, mean=0.0, std=resid_std)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_parameters(self, trainable_only: bool = True) -> int:
        """Return total parameter count (handling tied weights automatically)."""
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        loss_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        _, seq_len = idx.shape
        if seq_len > self.cfg.block_size:
            raise ValueError(
                f"Sequence length {seq_len} exceeds block_size {self.cfg.block_size}."
            )

        x = self.tok_emb(idx)
        if self.pos_emb is not None:
            pos = torch.arange(0, seq_len, dtype=torch.long, device=idx.device)
            x = x + self.pos_emb(pos).unsqueeze(0)
        x = self.drop(x)

        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)

        if targets is None:
            logits = self.lm_head(x[:, [-1], :])
            return logits, None

        logits = self.lm_head(x)
        flat_targets = targets.reshape(-1)
        if loss_mask is not None:
            flat_mask = loss_mask.reshape(-1).bool()
            if flat_mask.any():
                flat_targets = flat_targets.masked_fill(~flat_mask, -100)

        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            flat_targets,
            ignore_index=-100,
        )
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.25,
        top_k: int = 30,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
        stop_token_ids: Optional[set[int]] = None,
    ) -> torch.Tensor:
        """Autoregressively generate tokens with sampling controls and EOS stopping."""
        was_training = self.training
        self.eval()
        try:
            finished = torch.zeros(idx.size(0), dtype=torch.bool, device=idx.device)
            for _ in range(max_new_tokens):
                idx_cond = (
                    idx
                    if idx.size(1) <= self.cfg.block_size
                    else idx[:, -self.cfg.block_size :]
                )
                logits, _ = self(idx_cond)
                logits = logits[:, -1, :]

                if repetition_penalty != 1.0 and idx.size(1) > 0:
                    for b in range(idx.size(0)):
                        seen = torch.unique(idx[b])
                        scores = logits[b, seen]
                        logits[b, seen] = torch.where(
                            scores < 0,
                            scores * repetition_penalty,
                            scores / repetition_penalty,
                        )

                if temperature <= 0.0:
                    next_token = torch.argmax(logits, dim=-1, keepdim=True)
                else:
                    logits = logits / temperature
                    if top_k > 0:
                        k = min(top_k, logits.size(-1))
                        kth_vals = torch.topk(logits, k, dim=-1).values[:, [-1]]
                        logits = logits.masked_fill(logits < kth_vals, float("-inf"))

                    if 0.0 < top_p < 1.0:
                        sorted_logits, sorted_indices = torch.sort(
                            logits, descending=True, dim=-1
                        )
                        probs = F.softmax(sorted_logits, dim=-1)
                        cum_probs = torch.cumsum(probs, dim=-1)
                        remove_mask = cum_probs > top_p
                        remove_mask[:, 1:] = remove_mask[:, :-1].clone()
                        remove_mask[:, 0] = False
                        sorted_logits = sorted_logits.masked_fill(
                            remove_mask, float("-inf")
                        )
                        logits = torch.full_like(logits, float("-inf")).scatter_(
                            -1, sorted_indices, sorted_logits
                        )

                    probs = F.softmax(logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)

                idx = torch.cat((idx, next_token), dim=1)

                if stop_token_ids:
                    for b in range(idx.size(0)):
                        if int(next_token[b, 0].item()) in stop_token_ids:
                            finished[b] = True
                    if finished.all():
                        break
            return idx
        finally:
            if was_training:
                self.train()
