# ML Pipeline

Machine learning training, prediction, and model management for financial forecast.

---

## Directory Structure

```
ml/
├── features.py    — Feature engineering from stock prices, financial metrics, dividends
├── trainer.py     — XGBoost training, evaluation, model persistence
├── predictor.py   — Prediction with Monte Carlo confidence intervals
├── models.py      — Model registry queries (list, detail, feature importance, history)
├── router.py      — FastAPI endpoints for the full ML lifecycle
└── README.md
```

---

## Training Flow

```
Stock Prices
Financial Metrics
Dividends
       │
       ▼
   features.py
   ───────────
   • Moving averages (7, 30, 90 day)
   • Price volatility
   • Daily returns
   • Profit margin, D/E, ROE, ROA
   • Dividend yield
       │
       ▼
   trainer.py
   ─────────
   • Train/test split (80/20, chronological)
   • XGBoost regressor (200 trees, max_depth=6)
   • Evaluates: MAE, RMSE, R²
   • Saves model to ml_models/*.joblib
   • Registers model + metrics + feature importance in DB
```

### Usage

```python
from ml.trainer import train

result = await train(company_id="uuid-of-company", target="revenue_growth")
# Returns: {model_id, company_id, target, metrics, feature_importance}
```

### Target Options

Any numeric column available in the feature set can be a target. Common targets:

| Target | Description |
|---|---|
| `revenue_growth` | Projected revenue growth rate |
| `net_income` | Forecast net income |
| `close` | Future stock price |
| `profit_margin` | Predicted profit margin |
| `daily_return` | Expected daily return |

---

## Prediction Flow

```
Latest Company Data
       │
       ▼
   features.py → build_latest_features()
       │
       ▼
   predictor.py
   ────────────
   • Loads latest trained model (or specific model_id)
   • Generates point prediction
   • Monte Carlo simulation (100 iterations, 5% noise)
   • Computes 90% confidence interval (5th–95th percentile)
   • Stores result in prediction_runs + predictions
```

### Usage

```python
from ml.predictor import predict

result = await predict(
    company_id="uuid-of-company",
    target="revenue_growth",
    # model_id="optional-specific-model-uuid",
)
# Returns: {run_id, model_id, company_id, target,
#           predicted_value, confidence_interval: {lower, upper}}
```

---

## Model Registry

Read-only queries via `models.py`:

| Function | Returns |
|---|---|
| `list_models(company_id?)` | All models, optionally filtered by company |
| `get_model(model_id)` | Model details + metrics + feature importance |
| `get_feature_importance(model_id)` | Feature importance array (sorted desc) |
| `get_prediction_history(company_id)` | All predictions for a company |

---

## API Endpoints

Base: `/api/v1/ml`

| Method | Endpoint | Body / Query | Description |
|---|---|---|---|
| `POST` | `/train` | `{"companyId": "...", "target": "..."}` | Train a new model |
| `POST` | `/retrain` | `{"companyId": "...", "target": "..."}` | Retrain (same as train) |
| `POST` | `/predict` | `{"companyId": "...", "target": "...", "modelId": "..."}` | Generate prediction |
| `GET` | `/models` | `?company_id=...` | List trained models |
| `GET` | `/models/{id}` | — | Model detail with metrics |
| `GET` | `/predictions/{companyId}` | — | Prediction history |
| `GET` | `/features/{modelId}` | — | Feature importance |

### Example Requests

**Train a model:**
```json
POST /api/v1/ml/train
{
    "companyId": "550e8400-e29b-41d4-a716-446655440000",
    "target": "revenue_growth"
}
```

**Generate a prediction:**
```json
POST /api/v1/ml/predict
{
    "companyId": "550e8400-e29b-41d4-a716-446655440000",
    "target": "revenue_growth"
}
```

**Response:**
```json
{
    "run_id": "6ba7b810-9dad-11d1-80b4-00c04fd430c8",
    "model_id": "550e8400-e29b-41d4-a716-446655440000",
    "company_id": "550e8400-e29b-41d4-a716-446655440000",
    "target": "revenue_growth",
    "predicted_value": 12.45,
    "confidence_interval": {
        "lower": 8.23,
        "upper": 16.87
    }
}
```

---

## Database Tables

Managed by Drizzle. Python only reads/writes.

| Table | Key Columns | Purpose |
|---|---|---|
| `ml_models` | id, company_id, target, model_path, status, created_at | Model registry |
| `model_metrics` | model_id, mae, rmse, r2 | Evaluation results |
| `model_features` | model_id, feature_name, importance | Feature importance |
| `training_logs` | model_id, company_id, target, status, started_at, completed_at | Training audit trail |
| `prediction_runs` | id, model_id, company_id, target, created_at | Prediction run metadata |
| `predictions` | run_id, company_id, target, predicted_value, confidence_lower, confidence_upper | Prediction results |

---

## Dependencies

| Library | Usage |
|---|---|
| `scikit-learn` | Train/test split, evaluation metrics |
| `xgboost` | Primary model (XGBRegressor) |
| `lightgbm` | Alternative model option |
| `joblib` | Model serialization |
| `pandas` | Feature DataFrame construction |
| `numpy` | Numerical operations, Monte Carlo noise |

---

## Artifacts

Trained models are saved to `ai/ml_models/` as `.joblib` files. This directory is gitignored.

```
ai/ml_models/
├── <model-uuid-1>.joblib
├── <model-uuid-2>.joblib
└── ...
```
