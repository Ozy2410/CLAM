"""Shared configuration and deterministic seeding utilities for reproducible CLAM."""

from __future__ import annotations

import os
import random
import tomllib
from pathlib import Path
from typing import Any

import numpy as np


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    path = config_path if config_path is not None else repo_root() / "config.toml"
    with path.open("rb") as f:
        return tomllib.load(f)


def resolve_path(rel_or_abs: str | Path) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (repo_root() / p)


def get_dataset_paths(cfg: dict[str, Any], dataset: str) -> dict[str, Path]:
    datasets = cfg.get("datasets", {})
    if dataset not in datasets:
        valid = ", ".join(sorted(datasets))
        raise ValueError(f"Unknown dataset '{dataset}'. Expected one of: {valid}")
    ds_cfg = datasets[dataset]
    return {
        "data_dir": resolve_path(ds_cfg["data_dir"]),
        "csv_path": resolve_path(ds_cfg["csv_path"]),
        "checksum_file": resolve_path(ds_cfg["checksum_file"]),
        "output_dir": resolve_path(ds_cfg["output_dir"]),
    }


def seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
