"""FastAPI router for ML endpoints.

Endpoints:
  POST   /api/v1/ml/train              — Start model training
  POST   /api/v1/ml/predict            — Generate prediction
  POST   /api/v1/ml/retrain            — Retrain existing model
  GET    /api/v1/ml/models             — List trained models
  GET    /api/v1/ml/models/{id}        — Model details
  GET    /api/v1/ml/predictions/{company_id} — Prediction history
  GET    /api/v1/ml/features/{model_id}      — Feature importance
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ml.models import get_feature_importance, get_model, get_prediction_history, list_models
from ml.predictor import predict
from ml.trainer import train

router = APIRouter(prefix="/api/v1/ml", tags=["machine-learning"])


class TrainRequest(BaseModel):
    companyId: str
    target: str


class PredictRequest(BaseModel):
    companyId: str
    target: str
    modelId: str | None = None


@router.post("/train")
async def train_endpoint(body: TrainRequest):
    try:
        return await train(company_id=body.companyId, target=body.target)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/retrain")
async def retrain_endpoint(body: TrainRequest):
    try:
        return await train(company_id=body.companyId, target=body.target)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/predict")
async def predict_endpoint(body: PredictRequest):
    try:
        return await predict(
            company_id=body.companyId,
            target=body.target,
            model_id=body.modelId,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/models")
async def list_models_endpoint(company_id: str | None = None):
    return await list_models(company_id=company_id)


@router.get("/models/{model_id}")
async def get_model_endpoint(model_id: str):
    result = await get_model(model_id)
    if not result:
        raise HTTPException(status_code=404, detail="Model not found")
    return result


@router.get("/predictions/{company_id}")
async def predictions_endpoint(company_id: str):
    return await get_prediction_history(company_id)


@router.get("/features/{model_id}")
async def features_endpoint(model_id: str):
    result = await get_feature_importance(model_id)
    if not result:
        raise HTTPException(status_code=404, detail="No feature data found for this model")
    return result
