from unittest.mock import AsyncMock, MagicMock, patch

import pytest


@pytest.mark.asyncio
async def test_build_features_empty(mock_pool):
    mock_pool.acquire.return_value.__aenter__.return_value.fetch = AsyncMock(return_value=[])

    with patch("ml.features.get_pool", return_value=mock_pool):
        from ml.features import build_features
        result = await build_features("company-123")
        assert result.empty


@pytest.mark.asyncio
async def test_train_missing_target(mock_pool):
    mock_pool.acquire.return_value.__aenter__.return_value.fetch = AsyncMock(return_value=[])

    with patch("ml.trainer.get_pool", return_value=mock_pool), \
         patch("ml.trainer.build_features", return_value=__import__("pandas").DataFrame()):
        from ml.trainer import train
        with pytest.raises(ValueError, match="Target.*not found"):
            await train("company-123", "invalid_target")


@pytest.mark.asyncio
async def test_predict_no_model(mock_pool):
    mock_pool.acquire.return_value.__aenter__.return_value.fetchrow = AsyncMock(return_value=None)

    with patch("ml.predictor.get_pool", return_value=mock_pool):
        from ml.predictor import predict
        with pytest.raises(ValueError, match="No trained model found"):
            await predict("company-123", "revenue_growth")


@pytest.mark.asyncio
async def test_list_models(mock_pool):
    mock_pool.acquire.return_value.__aenter__.return_value.fetch = AsyncMock(
        return_value=[{"id": "m1", "company_id": "c1", "target": "revenue"}]
    )

    with patch("ml.models.get_pool", return_value=mock_pool):
        from ml.models import list_models
        result = await list_models()
        assert len(result) == 1
        assert result[0]["id"] == "m1"


@pytest.mark.asyncio
async def test_get_model_not_found(mock_pool):
    mock_pool.acquire.return_value.__aenter__.return_value.fetchrow = AsyncMock(return_value=None)

    with patch("ml.models.get_pool", return_value=mock_pool):
        from ml.models import get_model
        result = await get_model("nonexistent")
        assert result is None


@pytest.mark.asyncio
async def test_get_feature_importance(mock_pool):
    mock_pool.acquire.return_value.__aenter__.return_value.fetch = AsyncMock(
        return_value=[
            {"feature_name": "price_ma_30", "importance": 0.45},
            {"feature_name": "volatility", "importance": 0.30},
        ]
    )

    with patch("ml.models.get_pool", return_value=mock_pool):
        from ml.models import get_feature_importance
        result = await get_feature_importance("model-123")
        assert len(result) == 2
        assert result[0]["feature_name"] == "price_ma_30"
