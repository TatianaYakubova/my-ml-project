"""Tests for pipeline building and serialization."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

from ml_project.pipeline import build_pipeline, load_pipeline, save_pipeline


@pytest.fixture
def sample_df():
    import pandas as pd

    return pd.DataFrame(
        {
            "MedInc": [3.0, 5.0, 2.0, 8.0],
            "HouseAge": [10.0, 20.0, 30.0, 40.0],
            "AveRooms": [5.0, 6.0, 4.0, 7.0],
            "AveBedrms": [1.0, 1.1, 0.9, 1.2],
            "Population": [100.0, 200.0, 300.0, 400.0],
            "AveOccup": [2.0, 2.5, 3.0, 3.5],
            "Latitude": [34.0, 35.0, 36.0, 37.0],
            "Longitude": [-118.0, -119.0, -120.0, -121.0],
            "MedHouseVal": [1.5, 2.5, 1.0, 3.5],
        }
    )


def test_build_pipeline_returns_pipeline():
    model = LinearRegression()
    pipeline = build_pipeline(model)
    assert isinstance(pipeline, Pipeline)
    assert "preprocess" in pipeline.named_steps
    assert "model" in pipeline.named_steps


def test_pipeline_fit_predict(sample_df):
    X = sample_df.drop(columns=["MedHouseVal"])
    y = sample_df["MedHouseVal"]

    pipeline = build_pipeline(LinearRegression())
    pipeline.fit(X, y)
    preds = pipeline.predict(X)

    assert len(preds) == len(y)
    assert np.all(np.isfinite(preds))


def test_save_and_load_pipeline(tmp_path: Path, sample_df):
    X = sample_df.drop(columns=["MedHouseVal"])
    y = sample_df["MedHouseVal"]

    pipeline = build_pipeline(LinearRegression())
    pipeline.fit(X, y)

    path = tmp_path / "model.joblib"
    save_pipeline(pipeline, path)
    assert path.exists()

    loaded = load_pipeline(path)
    np.testing.assert_allclose(pipeline.predict(X), loaded.predict(X))
