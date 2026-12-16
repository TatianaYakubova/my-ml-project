"""Tests for pipeline building and serialization."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

from ml_project.pipeline import build_pipeline, load_pipeline, save_pipeline


@pytest.fixture
def sample_df():
    return pd.DataFrame(
        {
            "median_income": [3.0, 5.0, 2.0, 8.0],
            "total_bedrooms": [100.0, 200.0, 300.0, 400.0],
            "median_house_value": [1.5, 2.5, 1.0, 3.5],
        }
    )


def test_build_pipeline_returns_pipeline():
    pipeline = build_pipeline(LinearRegression())
    assert isinstance(pipeline, Pipeline)
    assert "model" in pipeline.named_steps


def test_pipeline_fit_predict(sample_df):
    X = sample_df.drop(columns=["median_house_value"])
    y = sample_df["median_house_value"]

    pipeline = build_pipeline(LinearRegression())
    pipeline.fit(X, y)
    preds = pipeline.predict(X)

    assert len(preds) == len(y)
    assert np.all(np.isfinite(preds))


def test_save_and_load_pipeline(tmp_path: Path, sample_df):
    X = sample_df.drop(columns=["median_house_value"])
    y = sample_df["median_house_value"]

    pipeline = build_pipeline(LinearRegression())
    pipeline.fit(X, y)

    path = tmp_path / "model.joblib"
    save_pipeline(pipeline, path)
    assert path.exists()

    loaded = load_pipeline(path)
    np.testing.assert_allclose(pipeline.predict(X), loaded.predict(X))