"""Inference layer: load trained pipeline and predict on new data."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ml_project.pipeline import load_pipeline
from ml_project.utils.config import Config
from ml_project.utils.logger import get_logger

logger = get_logger(__name__)

REQUIRED_COLUMNS = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]


def predict(df: pd.DataFrame, model_path: str | Path | None = None) -> pd.Series:
    """Возвращает предсказание MedHouseVal для входного DataFrame."""
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    path = model_path or Config().model_path
    pipeline = load_pipeline(path)
    logger.info("Loaded pipeline from %s", path)
    return pd.Series(pipeline.predict(df[REQUIRED_COLUMNS]), name="MedHouseVal")
