from __future__ import annotations

import glob
import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


def ensure_dirs(*paths: str | Path) -> None:
    for path in paths:
        Path(path).mkdir(parents=True, exist_ok=True)


def read_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def write_json(path: str | Path, data: dict[str, Any]) -> None:
    ensure_dirs(Path(path).parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True, default=str)


def expand_inputs(patterns: list[str]) -> list[str]:
    out: list[str] = []
    for pattern in patterns:
        matches = glob.glob(pattern)
        out.extend(matches if matches else [pattern])
    return sorted(set(out))


def read_many_csv(patterns: list[str]) -> pd.DataFrame:
    files = [p for p in expand_inputs(patterns) if Path(p).exists()]
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_csv(p) for p in files], ignore_index=True)

