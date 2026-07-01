"""Model training pipeline.

Trains XGBoost models on engineered features for a given company and target variable.
Logs metrics, feature importance, and saves the trained model to disk and DB.

Flow:
  1. Build features for a company
  2. Prepare X (features) and y (target)
  3. Train/test split
  4. Train XGBoost regressor
  5. Evaluate (MAE, RMSE, R2)
  6. Log metrics and feature importance to DB
  7. Save model artifact to disk
  8. Register model in ml_models table
"""

import json
import uuid
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

from database import get_pool
from ml.features import build_features

_MODELS_DIR = Path(__file__).resolve().parent.parent / "ml_models"


def _ensure_models_dir() -> None:
    _MODELS_DIR.mkdir(parents=True, exist_ok=True)


async def train(company_id: str, target: str, test_size: float = 0.2) -> dict:
    _ensure_models_dir()

    df = await build_features(company_id)
    if df.empty or target not in df.columns:
        raise ValueError(f"Target '{target}' not found in feature set for company {company_id}")

    feature_cols = [c for c in df.columns if c != target]
    X = df[feature_cols].values
    y = df[target].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, shuffle=False
    )

    model = XGBRegressor(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    metrics = {
        "mae": float(mean_absolute_error(y_test, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "r2": float(r2_score(y_test, y_pred)),
    }

    model_id = str(uuid.uuid4())
    model_path = _MODELS_DIR / f"{model_id}.joblib"
    joblib.dump(model, model_path)

    importance = {feature_cols[i]: float(v) for i, v in enumerate(model.feature_importances_)}

    pool = await get_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO ml_models (id, company_id, target, model_path, status)
            VALUES ($1, $2, $3, $4, 'trained')
            """,
            model_id,
            company_id,
            target,
            str(model_path),
        )

        await conn.execute(
            """
            INSERT INTO model_metrics (model_id, mae, rmse, r2)
            VALUES ($1, $2, $3, $4)
            """,
            model_id,
            metrics["mae"],
            metrics["rmse"],
            metrics["r2"],
        )

        for feat_name, feat_imp in importance.items():
            await conn.execute(
                """
                INSERT INTO model_features (model_id, feature_name, importance)
                VALUES ($1, $2, $3)
                """,
                model_id,
                feat_name,
                feat_imp,
            )

    return {
        "model_id": model_id,
        "company_id": company_id,
        "target": target,
        "metrics": metrics,
        "feature_importance": importance,
    }
