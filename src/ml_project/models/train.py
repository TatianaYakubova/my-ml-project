"""Training entry point for California housing model."""
from __future__ import annotations

from pathlib import Path

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import train_test_split

from ml_project.data.loader import load_data
from ml_project.pipeline import build_pipeline, save_pipeline
from ml_project.utils.config import Config
from ml_project.utils.logger import get_logger

logger = get_logger(__name__)


def train(config: Config) -> None:
    df = load_data(config.data_path)
    X = df.drop(columns=[config.target])
    y = df[config.target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.test_size, random_state=config.random_state
    )

    model = RandomForestRegressor(
        n_estimators=getattr(config, "n_estimators", 100),
        random_state=config.random_state,
        n_jobs=-1,
    )
    pipeline = build_pipeline(model)
    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = root_mean_squared_error(y_test, preds)
    logger.info("MAE=%.2f RMSE=%.2f", mae, rmse)

    out = Path(config.model_path)
    save_pipeline(pipeline, out)
    logger.info("Pipeline saved to %s", out)


if __name__ == "__main__":
    train(Config.from_yaml())
