"""Model registry queries.

Read-only helpers for listing models, fetching model details,
retrieving feature importance, and prediction history.

All writes happen through trainer.py and predictor.py.
"""

from database import get_pool


async def list_models(company_id: str | None = None) -> list[dict]:
    pool = await get_pool()
    async with pool.acquire() as conn:
        if company_id:
            rows = await conn.fetch(
                "SELECT * FROM ml_models WHERE company_id = $1 ORDER BY created_at DESC",
                company_id,
            )
        else:
            rows = await conn.fetch("SELECT * FROM ml_models ORDER BY created_at DESC")

    return [dict(r) for r in rows]


async def get_model(model_id: str) -> dict | None:
    pool = await get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow("SELECT * FROM ml_models WHERE id = $1", model_id)
        if not row:
            return None
        metrics = await conn.fetchrow(
            "SELECT * FROM model_metrics WHERE model_id = $1", model_id
        )
        features = await conn.fetch(
            "SELECT feature_name, importance FROM model_features WHERE model_id = $1 ORDER BY importance DESC",
            model_id,
        )
    return {
        **dict(row),
        "metrics": dict(metrics) if metrics else None,
        "feature_importance": [dict(f) for f in features],
    }


async def get_feature_importance(model_id: str) -> list[dict]:
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT feature_name, importance FROM model_features WHERE model_id = $1 ORDER BY importance DESC",
            model_id,
        )
    return [dict(r) for r in rows]


async def get_prediction_history(company_id: str) -> list[dict]:
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT p.*, pr.created_at
            FROM predictions p
            JOIN prediction_runs pr ON pr.id = p.run_id
            WHERE p.company_id = $1
            ORDER BY pr.created_at DESC
            """,
            company_id,
        )
    return [dict(r) for r in rows]
