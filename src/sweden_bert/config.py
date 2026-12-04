"""Settings shared by the data pipeline and training, loaded from src/config.yaml."""

from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILE = ROOT / "src" / "config.yaml"

ARTIFACTS_DIR = ROOT / "artifacts"
# Downloaded source data
RAW_DIR = ARTIFACTS_DIR / "raw"
# Starter data and the degraded response cache
INPUT_DIR = ARTIFACTS_DIR / "inputs"
# Directory for storing preprocessed files
INTERIM_DIR = ARTIFACTS_DIR / "interim"
# Directory for storing final datasets used for training
DATASET_DIR = ARTIFACTS_DIR / "dataset"
# Stanza models used for annotation
STANZA_DIR = ARTIFACTS_DIR / "stanza"
# Fine-tuned models, one directory per run
MODELS_DIR = ARTIFACTS_DIR / "models"


@dataclass(frozen=True)
class RunConfig:
    """One training run."""

    # Hub id, or an absolute local model directory when revision is None
    model: str
    revision: str | None
    data: Path
    epochs: int
    lr: float


@dataclass(frozen=True)
class Config:
    seed: int

    # Scoring
    published_model: str
    published_revision: str
    scoring_batch_size: int
    scoring_max_length: int

    # Training
    training_batch_size: int
    training_max_length: int
    weight_decay: float
    warmup_ratio: float
    grad_clip: float

    # Runs
    runs: dict[str, RunConfig]


def _run_config(raw: dict) -> RunConfig:
    local = raw["revision"] is None
    return RunConfig(
        model=str(ROOT / raw["model"]) if local else raw["model"],
        revision=raw["revision"],
        data=ROOT / raw["data"],
        epochs=raw["epochs"],
        lr=float(raw["lr"]),
    )


def load_config() -> Config:
    raw = yaml.safe_load(CONFIG_FILE.read_text(encoding="utf-8"))
    runs = {name: _run_config(run) for name, run in raw.pop("runs").items()}
    return Config(**raw, runs=runs)


CONFIG = load_config()
