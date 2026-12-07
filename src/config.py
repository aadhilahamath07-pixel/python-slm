"""Configuration system for PySLM (Python-Only Small Language Model).

Provides dataclass-based configurations for CPU-safe v1 (compact BPE/char) and
v2 (BPE + RoPE) models, Python code & Q&A dataset preparation, tokenizer
settings, training hyperparameters, guarded text generation, and project paths.
Supports JSON and optional YAML serialization as well as environment overrides.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional


PROMPT_TOKEN = "<|prompt|>"
RESPONSE_TOKEN = "<|response|>"
CODE_START_TOKEN = "<|code|>"
CODE_END_TOKEN = "<|endcode|>"


def resolve_project_root() -> Path:
    """Resolve the project root directory without hardcoded paths."""
    env_root = os.environ.get("PYSLM_ROOT") or os.environ.get("TINYSLM_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    return Path(__file__).resolve().parent.parent


def default_cpu_threads() -> int:
    """Choose a balanced PyTorch CPU thread count for an 8 GB Windows laptop.

    Using up to 4 threads targets performance cores without oversubscribing
    efficiency cores or starving background OS processes.
    Override with PYSLM_NUM_THREADS (or TINYSLM_NUM_THREADS).
    """
    env_threads = os.environ.get("PYSLM_NUM_THREADS") or os.environ.get(
        "TINYSLM_NUM_THREADS"
    )
    if env_threads:
        try:
            return max(1, int(env_threads))
        except ValueError:
            pass
    cpu_count = os.cpu_count() or 4
    return min(4, max(1, cpu_count))


@dataclass
class PathsConfig:
    """Filesystem paths for data, checkpoints, logs, and reports."""

    project_root: str = field(default_factory=lambda: str(resolve_project_root()))
    data_raw_dir: str = ""
    data_processed_dir: str = ""
    tokenizer_dir: str = ""
    checkpoints_dir: str = ""
    logs_dir: str = ""
    reports_dir: str = ""
    figures_dir: str = ""

    def __post_init__(self) -> None:
        root = Path(self.project_root)
        if not self.data_raw_dir:
            self.data_raw_dir = str(root / "data" / "raw")
        if not self.data_processed_dir:
            self.data_processed_dir = str(root / "data" / "processed")
        if not self.tokenizer_dir:
            self.tokenizer_dir = str(root / "data" / "tokenizer")
        if not self.checkpoints_dir:
            self.checkpoints_dir = str(root / "checkpoints")
        if not self.logs_dir:
            self.logs_dir = str(root / "logs")
        if not self.reports_dir:
            self.reports_dir = str(root / "reports")
        if not self.figures_dir:
            self.figures_dir = str(Path(self.reports_dir) / "figures")

    def ensure_dirs(self) -> None:
        """Create all configured directories if they do not exist."""
        for attr in (
            self.data_raw_dir,
            self.data_processed_dir,
            self.tokenizer_dir,
            self.checkpoints_dir,
            self.logs_dir,
            self.reports_dir,
            self.figures_dir,
        ):
            Path(attr).mkdir(parents=True, exist_ok=True)


SubsetPreset = Literal["smoke", "small", "medium", "full"]

SUBSET_PRESET_COUNTS: dict[str, tuple[int, int, int]] = {
    "smoke": (300, 50, 50),
    "small": (3_000, 350, 350),
    "medium": (8_000, 800, 800),
    "full": (20_000, 1_500, 1_500),
}


@dataclass
class DataConfig:
    """Python code, Q&A, and refusal dataset configuration."""

    dataset_source: Literal["curated", "huggingface", "hybrid"] = "curated"
    hf_dataset_name: str = "iamtarun/python_code_instructions_18k_alpaca"
    subset_preset: SubsetPreset = "small"
    num_train_examples: int = 3_000
    num_val_examples: int = 350
    num_test_examples: int = 350
    min_chars: int = 20
    max_chars: int = 2_000
    include_refusal_ratio: float = 0.12
    streaming: bool = True
    seed: int = 42

    def apply_preset(self, preset: SubsetPreset) -> None:
        """Apply a named subset preset (smoke, small, medium, full)."""
        if preset not in SUBSET_PRESET_COUNTS:
            raise ValueError(
                f"Unknown subset preset '{preset}'. "
                f"Expected one of {list(SUBSET_PRESET_COUNTS)}."
            )
        self.subset_preset = preset
        train_n, val_n, test_n = SUBSET_PRESET_COUNTS[preset]
        self.num_train_examples = train_n
        self.num_val_examples = val_n
        self.num_test_examples = test_n


@dataclass
class TokenizerConfig:
    """Tokenizer configuration for BPE (default) or character-level mode."""

    mode: Literal["char", "bpe"] = "bpe"
    vocab_size: int = 4_096  # Auto-determined for 'char'; 2048/4096 for 'bpe'
    special_tokens: list[str] = field(
        default_factory=lambda: [
            "<pad>",
            "<unk>",
            "<bos>",
            "<eos>",
            PROMPT_TOKEN,
            RESPONSE_TOKEN,
            CODE_START_TOKEN,
            CODE_END_TOKEN,
        ]
    )
    min_frequency: int = 2
    pad_token: str = "<pad>"
    unk_token: str = "<unk>"
    bos_token: str = "<bos>"
    eos_token: str = "<eos>"


@dataclass
class ModelConfig:
    """Decoder-only Transformer architecture configuration for PyGPT."""

    version: Literal["v1", "v2"] = "v2"
    vocab_size: int = 4_096  # Updated automatically after tokenizer fitting
    block_size: int = 256
    d_model: int = 192
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 768
    dropout: float = 0.1
    pos_encoding: Literal["learned", "rope"] = "rope"
    tie_weights: bool = True
    bias: bool = False

    def validate(self) -> None:
        """Validate architectural invariants and CPU-safety constraints."""
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})."
            )
        if self.block_size <= 0 or self.d_model <= 0 or self.n_layers <= 0:
            raise ValueError("block_size, d_model, and n_layers must be positive.")
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive.")
        if self.pos_encoding == "rope" and (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError("RoPE requires head_dim (d_model // n_heads) to be even.")

    def estimate_parameters(self) -> int:
        """Estimate total trainable parameter count for this configuration."""
        token_emb = self.vocab_size * self.d_model
        pos_emb = (
            self.block_size * self.d_model if self.pos_encoding == "learned" else 0
        )
        # Per block: QKV + proj (4 * d^2) + MLP (2 * d * d_ff) + 2 LayerNorms (4 * d)
        per_layer = (
            4 * self.d_model * self.d_model
            + 2 * self.d_model * self.d_ff
            + 4 * self.d_model
        )
        final_ln = 2 * self.d_model
        lm_head = 0 if self.tie_weights else self.vocab_size * self.d_model
        return token_emb + pos_emb + self.n_layers * per_layer + final_ln + lm_head


@dataclass
class TrainConfig:
    """CPU-safe training hyperparameters and checkpointing settings."""

    device: str = field(
        default_factory=lambda: os.environ.get(
            "PYSLM_DEVICE", os.environ.get("TINYSLM_DEVICE", "cpu")
        )
    )
    num_threads: int = field(default_factory=default_cpu_threads)
    num_workers: int = 0  # Avoid Windows DataLoader multiprocessing overhead/errors
    use_amp: bool = False  # Never use mixed precision on CPU
    batch_size: int = 8
    gradient_accumulation_steps: int = 4
    learning_rate: float = 8e-4
    min_lr: float = 8e-5
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    warmup_steps: int = 100
    max_steps: int = 2_000
    eval_interval: int = 200
    eval_batches: int = 20
    checkpoint_interval: int = 400
    sample_interval: int = 200
    log_interval: int = 25
    early_stopping_patience: int = 8
    mask_prompt_loss: bool = True
    use_wandb: bool = False
    wandb_project: str = "pyslm"
    resume_from: Optional[str] = None
    seed: int = 42

    def validate(self) -> None:
        """Ensure CPU-safe defaults are respected."""
        if self.device != "cpu":
            raise ValueError(
                f"This project targets CPU-only execution, got device='{self.device}'."
            )
        if self.use_amp:
            raise ValueError("Mixed precision (use_amp=True) is disabled for CPU training.")
        if self.num_workers != 0:
            raise ValueError("num_workers must be 0 on Windows to avoid multiprocessing issues.")


@dataclass
class GenerationConfig:
    """Sampling, Python-guard, and text generation parameters."""

    prompt: str = "Write a Python function to add two numbers."
    max_new_tokens: int = 180
    temperature: float = 0.25
    top_k: int = 30
    top_p: float = 0.9
    repetition_penalty: float = 1.1
    stop_tokens: list[str] = field(default_factory=lambda: ["<eos>"])
    enforce_python_only: bool = True
    seed: Optional[int] = None


@dataclass
class ProjectConfig:
    """Top-level configuration aggregating all PySLM subsystems."""

    experiment_name: str = "pyslm_v2_bpe"
    paths: PathsConfig = field(default_factory=PathsConfig)
    data: DataConfig = field(default_factory=DataConfig)
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)

    def validate(self) -> None:
        """Validate all sub-configurations."""
        self.model.validate()
        self.train.validate()
        max_cap = 3_500_000 if self.model.version == "v1" else 5_000_000
        if self.model.estimate_parameters() > max_cap:
            raise ValueError(
                f"{self.model.version} model exceeds the {max_cap:,} parameter CPU safety cap "
                f"({self.model.estimate_parameters():,} params)."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain dictionary."""
        return asdict(self)

    def save(self, path: str | Path) -> Path:
        """Save configuration to JSON or YAML based on file extension."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict()
        suffix = out_path.suffix.lower()
        if suffix in {".yaml", ".yml"}:
            try:
                import yaml
            except ImportError as exc:
                raise RuntimeError(
                    "PyYAML is required to save YAML config files. Install pyyaml or use .json."
                ) from exc
            out_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
        else:
            out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ProjectConfig":
        """Reconstruct ProjectConfig from a dictionary."""
        return cls(
            experiment_name=raw.get("experiment_name", "pyslm_v2_bpe"),
            paths=PathsConfig(**raw.get("paths", {})),
            data=DataConfig(**raw.get("data", {})),
            tokenizer=TokenizerConfig(**raw.get("tokenizer", {})),
            model=ModelConfig(**raw.get("model", {})),
            train=TrainConfig(**raw.get("train", {})),
            generation=GenerationConfig(**raw.get("generation", {})),
        )

    @classmethod
    def load(cls, path: str | Path) -> "ProjectConfig":
        """Load configuration from a JSON or YAML file."""
        in_path = Path(path)
        if not in_path.exists():
            raise FileNotFoundError(f"Config file not found: {in_path}")
        text = in_path.read_text(encoding="utf-8")
        if in_path.suffix.lower() in {".yaml", ".yml"}:
            try:
                import yaml
            except ImportError as exc:
                raise RuntimeError(
                    "PyYAML is required to load YAML config files. Install pyyaml or use .json."
                ) from exc
            raw = yaml.safe_load(text) or {}
        else:
            raw = json.loads(text)
        cfg = cls.from_dict(raw)
        cfg.validate()
        return cfg


def get_v1_config(subset_preset: SubsetPreset = "small") -> ProjectConfig:
    """Build the lightweight CPU-safe v1 configuration (~1.0M params, char-level)."""
    data = DataConfig(dataset_source="curated")
    data.apply_preset(subset_preset)
    cfg = ProjectConfig(
        experiment_name="pyslm_v1_char",
        data=data,
        tokenizer=TokenizerConfig(mode="char", vocab_size=0),
        model=ModelConfig(
            version="v1",
            vocab_size=128,
            block_size=192,
            d_model=128,
            n_layers=4,
            n_heads=4,
            d_ff=512,
            dropout=0.1,
            pos_encoding="learned",
            tie_weights=True,
        ),
        train=TrainConfig(
            batch_size=16,
            gradient_accumulation_steps=2,
            learning_rate=1e-3,
            min_lr=1e-4,
            warmup_steps=100,
            max_steps=2_000,
            eval_interval=200,
            checkpoint_interval=400,
        ),
    )
    cfg.validate()
    return cfg


def get_v2_config(subset_preset: SubsetPreset = "small") -> ProjectConfig:
    """Build the default PySLM v2 configuration (~2.56M params, BPE 4096 + RoPE)."""
    data = DataConfig(dataset_source="curated")
    data.apply_preset(subset_preset)
    cfg = ProjectConfig(
        experiment_name="pyslm_v2_bpe",
        data=data,
        tokenizer=TokenizerConfig(mode="bpe", vocab_size=4_096, min_frequency=2),
        model=ModelConfig(
            version="v2",
            vocab_size=4_096,
            block_size=256,
            d_model=192,
            n_layers=4,
            n_heads=4,
            d_ff=768,
            dropout=0.1,
            pos_encoding="rope",
            tie_weights=True,
        ),
        train=TrainConfig(
            batch_size=8,
            gradient_accumulation_steps=4,
            learning_rate=8e-4,
            min_lr=8e-5,
            warmup_steps=100,
            max_steps=2_500,
            eval_interval=250,
            checkpoint_interval=500,
        ),
    )
    cfg.validate()
    return cfg


def get_smoke_config() -> ProjectConfig:
    """Build a fast smoke-test configuration for CPU verification."""
    cfg = get_v2_config(subset_preset="smoke")
    cfg.experiment_name = "pyslm_smoke"
    cfg.tokenizer.vocab_size = 512
    cfg.tokenizer.min_frequency = 1
    cfg.model.vocab_size = 512
    cfg.model.block_size = 128
    cfg.model.d_model = 96
    cfg.model.n_layers = 2
    cfg.model.n_heads = 4
    cfg.model.d_ff = 384
    cfg.train.batch_size = 8
    cfg.train.gradient_accumulation_steps = 1
    cfg.train.max_steps = 40
    cfg.train.warmup_steps = 5
    cfg.train.eval_interval = 20
    cfg.train.eval_batches = 4
    cfg.train.checkpoint_interval = 20
    cfg.train.sample_interval = 20
    cfg.train.log_interval = 10
    cfg.validate()
    return cfg


def get_config(preset: Literal["v1", "v2", "smoke"] = "v2") -> ProjectConfig:
    """Return a named ProjectConfig preset."""
    if preset == "v1":
        return get_v1_config()
    if preset == "v2":
        return get_v2_config()
    if preset == "smoke":
        return get_smoke_config()
    raise ValueError(f"Unknown config preset '{preset}'. Choose 'v1', 'v2', or 'smoke'.")


if __name__ == "__main__":
    for name in ("smoke", "v1", "v2"):
        c = get_config(name)  # type: ignore[arg-type]
        print(
            f"[{name}] version={c.model.version} tokenizer={c.tokenizer.mode} "
            f"block={c.model.block_size} d_model={c.model.d_model} "
            f"est_params={c.model.estimate_parameters():,} device={c.train.device} "
            f"threads={c.train.num_threads}"
        )
