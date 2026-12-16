"""Inference layer: load trained pipeline and predict on new data."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ml_project.pipeline import load_pipeline
from ml_project.utils.config import Config
from ml_project.utils.logger import get_logger

logger = get_logger(__name__)


def predict(df: pd.DataFrame, model_path: str | Path | None = None) -> pd.Series:
    """Возвращает предсказание для входного DataFrame.

    DataFrame должен быть уже предобработан (после preprocess.py)
    и содержать те же признаки, что использовались при обучении.
    """
    path = model_path or Config.from_yaml().model_path
    pipeline = load_pipeline(path)
    logger.info("Loaded pipeline from %s", path)
    return pd.Series(pipeline.predict(df), name="prediction")