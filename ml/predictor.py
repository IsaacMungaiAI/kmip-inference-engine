"""Prediction pipeline.

Loads a trained model, builds latest features for a company,
generates a prediction with confidence intervals, and stores the result.

Flow:
  1. Load latest model for company + target (or specific model_id)
  2. Build latest feature vector
  3. Predict with confidence intervals (via quantile or ensemble variance)
  4. Store in prediction_runs and predictions tables
"""

import uuid

import joblib
import numpy as np

from database import get_pool
from ml.features import build_latest_features


async def predict(
    company_id: str,
    target: str,
    model_id: str | None = None,
) -> dict:
    pool = await get_pool()

    if model_id is None:
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT id, model_path FROM ml_models
                WHERE company_id = $1 AND target = $2 AND status = 'trained'
                ORDER BY created_at DESC LIMIT 1
                """,
                company_id,
                target,
            )
            if not row:
                raise ValueError(f"No trained model found for {company_id}/{target}")
            model_id = row["id"]
            model_path = row["model_path"]
    else:
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT model_path FROM ml_models WHERE id = $1", model_id
            )
            if not row:
                raise ValueError(f"Model {model_id} not found")
            model_path = row["model_path"]

    model = joblib.load(model_path)

    latest = await build_latest_features(company_id)
    if latest.empty:
        raise ValueError(f"No feature data available for company {company_id}")

    X = latest.values
    prediction = float(model.predict(X)[0])

    preds = []
    for _ in range(100):
        noise = np.random.normal(0, 0.05, X.shape[1])
        preds.append(float(model.predict(X + noise * X)[0]))
    preds = np.array(preds)
    lower = float(np.percentile(preds, 5))
    upper = float(np.percentile(preds, 95))

    run_id = str(uuid.uuid4())

    async with pool.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO prediction_runs (id, model_id, company_id, target)
            VALUES ($1, $2, $3, $4)
            """,
            run_id,
            model_id,
            company_id,
            target,
        )

        await conn.execute(
            """
            INSERT INTO predictions (run_id, company_id, target, predicted_value,
                                     confidence_lower, confidence_upper)
            VALUES ($1, $2, $3, $4, $5, $6)
            """,
            run_id,
            company_id,
            target,
            prediction,
            lower,
            upper,
        )

    return {
        "run_id": run_id,
        "model_id": model_id,
        "company_id": company_id,
        "target": target,
        "predicted_value": prediction,
        "confidence_interval": {"lower": lower, "upper": upper},
    }
