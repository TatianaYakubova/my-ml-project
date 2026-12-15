"""Tests for inference layer (product.py)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from ml_project.pipeline import build_pipeline, save_pipeline
from ml_project.product import REQUIRED_COLUMNS, predict


@pytest.fixture
def input_df():
    return pd.DataFrame(
        {
            "MedInc": [3.0, 5.0],
            "HouseAge": [10.0, 20.0],
            "AveRooms": [5.0, 6.0],
            "AveBedrms": [1.0, 1.1],
            "Population": [100.0, 200.0],
            "AveOccup": [2.0, 2.5],
            "Latitude": [34.0, 35.0],
            "Longitude": [-118.0, -119.0],
        }
    )


@pytest.fixture
def saved_model(tmp_path: Path):
    train_df = pd.DataFrame(
        {
            "MedInc": [3.0, 5.0, 2.0, 8.0],
            "HouseAge": [10.0, 20.0, 30.0, 40.0],
            "AveRooms": [5.0, 6.0, 4.0, 7.0],
            "AveBedrms": [1.0, 1.1, 0.9, 1.2],
            "Population": [100.0, 200.0, 300.0, 400.0],
            "AveOccup": [2.0, 2.5, 3.0, 3.5],
            "Latitude": [34.0, 35.0, 36.0, 37.0],
            "Longitude": [-118.0, -119.0, -120.0, -121.0],
        }
    )
    y = pd.Series([1.5, 2.5, 1.0, 3.5])

    pipeline = build_pipeline(LinearRegression())
    pipeline.fit(train_df, y)

    path = tmp_path / "model.joblib"
    save_pipeline(pipeline, path)
    return path


def test_predict_returns_series(input_df, saved_model):
    result = predict(input_df, model_path=saved_model)
    assert isinstance(result, pd.Series)
    assert len(result) == len(input_df)
    assert result.name == "MedHouseVal"
    assert result.notna().all()


def test_predict_missing_columns_raises(input_df, saved_model):
    bad = input_df.drop(columns=["MedInc"])
    with pytest.raises(ValueError, match="Missing required columns"):
        predict(bad, model_path=saved_model)


def test_required_columns_match_dataset():
    expected = {
        "MedInc",
        "HouseAge",
        "AveRooms",
        "AveBedrms",
        "Population",
        "AveOccup",
        "Latitude",
        "Longitude",
    }
    assert set(REQUIRED_COLUMNS) == expected
