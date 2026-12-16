"""Tests for inference layer (product.py)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from ml_project.pipeline import build_pipeline, save_pipeline
from ml_project.product import predict


@pytest.fixture
def input_df():
    return pd.DataFrame(
        {
            "median_income": [3.0, 5.0],
            "total_bedrooms": [100.0, 200.0],
        }
    )


@pytest.fixture
def saved_model(tmp_path: Path):
    train_df = pd.DataFrame(
        {
            "median_income": [3.0, 5.0, 2.0, 8.0],
            "total_bedrooms": [100.0, 200.0, 300.0, 400.0],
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
    assert result.name == "prediction"


def test_predict_on_unfitted_model_raises(input_df):
    with pytest.raises(Exception):
        predict(input_df, model_path="nonexistent.joblib")