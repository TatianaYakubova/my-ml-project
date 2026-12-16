"""Загрузка конфигурации из YAML."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path = "configs/config.yaml") -> dict[str, Any]:
    """Читает YAML-конфиг и возвращает словарь."""
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Конфиг не найден: {config_path.resolve()}")

    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@dataclass
class Config:
    """Параметры запуска обучения и инференса."""

    data_path: str = "data/housing.csv"
    target: str = "median_house_value"
    test_size: float = 0.2
    random_state: int = 42
    model_path: str = "models/model.joblib"
    n_estimators: int = 100

    @classmethod
    def from_yaml(cls, path: str | Path = "configs/config.yaml") -> "Config":
        raw = load_config(path)
        data = raw.get("data", {})
        model = raw.get("model", {})
        return cls(
            data_path=data.get("path", cls.data_path),
            target=data.get("target", cls.target),
            test_size=data.get("test_size", cls.test_size),
            random_state=data.get("random_state", cls.random_state),
            model_path=model.get("path", cls.model_path),
            n_estimators=model.get("n_estimators", cls.n_estimators),
        )
