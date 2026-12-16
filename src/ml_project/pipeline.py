"""End-to-end ML pipeline: model wrapper and serialization."""
from __future__ import annotations

from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline


def build_pipeline(model) -> Pipeline:
    """Оборачивает модель в sklearn Pipeline."""
    return Pipeline(steps=[("model", model)])


def save_pipeline(pipeline: Pipeline, path: str | Path) -> None:
    """Сохраняет обученный пайплайн через joblib."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)


def load_pipeline(path: str | Path) -> Pipeline:
    """Загружает сохранённый пайплайн."""
    return joblib.load(path)