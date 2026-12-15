"""End-to-end ML pipeline: preprocessing + model."""
from __future__ import annotations

import joblib
from pathlib import Path

from sklearn.pipeline import Pipeline

from ml_project.features.preprocess import build_preprocessor
from ml_project.utils.config import Config


def build_pipeline(model) -> Pipeline:
    """Собирает препроцессор и модель в единый sklearn Pipeline."""
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            ("model", model),
        ]
    )


def save_pipeline(pipeline: Pipeline, path: str | Path) -> None:
    """Сохраняет обученный пайплайн через joblib."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)


def load_pipeline(path: str | Path) -> Pipeline:
    """Загружает сохранённый пайплайн."""
    return joblib.load(path)
