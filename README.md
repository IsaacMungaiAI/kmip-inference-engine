# KMIP AI

AI-powered financial analysis platform that ingests, extracts, summarizes, and queries annual financial reports using LLMs, RAG and machine learning.

## Architecture

```
                     ┌─────────────────┐
                     │   FastAPI App    │
                     │  (port 8000)     │
                     └─────┬───────┬───┘
                           │       │
              ┌────────────┘       └──────────────┐
              │                                      │
     ┌────────▼────────┐                 ┌──────────▼──────────┐
     │   PostgreSQL     │                 │   Qdrant (Vector DB)│
     │  (Neon / asyncpg)│                 │   port 6333         │
     └─────────────────┘                 └─────────────────────┘
```

## Services

### Report Ingestion
Parse PDF annual reports, chunk text, generate embeddings, and store them in the vector database.

`ingestion/` — `pdf_loader`, `chunker`, `cleaner`, `embedder`, `ingest`

### Structured Extraction
Extract key financial data points from reports using LLM prompts.

`extraction/` — `management`, `dividends`, `risks`, `outlook`

### Summarization
Generate summaries at multiple levels of detail and analyze sentiment via Gemini.

`summarizer/` — `executive`, `investor`, `beginner`, `sentiment`

### RAG Chat
Ask natural-language questions about a company's latest financial report using retrieval-augmented generation.

`rag/` — `retriever`, `reranker`, `prompt_builder`, `assistant`

### ML Forecasting
Train XGBoost/LightGBM models on historical financial data and generate predictions with Monte Carlo confidence intervals.

`ml/` — `features`, `trainer`, `predictor`, `models` (see [ml/README.md](ml/README.md))

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/v1/health` | Health check |
| `POST` | `/api/v1/chat` | Ask a question about a company report |
| `POST` | `/api/v1/compare` | Compare two companies' reports |
| `POST` | `/api/v1/summaries/generate` | Generate a summary (executive/investor/beginner/sentiment) |
| `GET` | `/api/v1/summaries/{company_id}` | Get stored summaries for a company |
| `POST` | `/api/v1/ml/train` | Train a forecasting model |
| `POST` | `/api/v1/ml/predict` | Generate a prediction |
| `GET` | `/api/v1/ml/models` | List trained models |
| `GET` | `/api/v1/ml/models/{id}` | Model details and metrics |
| `GET` | `/api/v1/ml/predictions/{company_id}` | Prediction history |
| `GET` | `/api/v1/ml/features/{model_id}` | Feature importance |

## Quick Start

### Prerequisites

- Python 3.12+
- PostgreSQL (or a Neon connection string)
- Qdrant (or use the docker-compose setup)
- Google Gemini API key

### Setup

```bash
python -m venv .venv
.venv\Scripts\activate     # Windows
pip install -r requirements.txt
```

Copy `.env` and configure your credentials:

```env
DATABASE_URL=postgresql://user:pass@host/db
GEMINI_API_KEY=your_gemini_key
QDRANT_URL=http://localhost:6333
EMBEDDING_MODEL_NAME=text-embedding-004
ENVIRONMENT=development
```

### Run

```bash
uvicorn main:app --reload --port 8000
```

### Docker

```bash
docker-compose up --build
```

Starts the AI service on port 8000 and Qdrant on port 6333.

## Project Structure

```
ai/
├── api/              # FastAPI route handlers
│   ├── chat.py
│   ├── compare.py
│   └── summarize.py
├── extraction/       # Structured data extraction from reports
├── ingestion/        # PDF loading, chunking, embedding pipeline
├── ml/               # ML training, prediction, model registry
├── prompts/          # LLM prompt templates
├── rag/              # Retrieval-augmented generation pipeline
├── summarizer/       # Multi-level summary generation
├── tests/
├── config.py         # Settings via pydantic-settings
├── database.py       # asyncpg connection pool
├── main.py           # FastAPI application entry point
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## Dependencies

| Library | Purpose |
|---------|---------|
| FastAPI / uvicorn | API framework |
| asyncpg | PostgreSQL async driver |
| LangChain + google-genai | LLM integration (Gemini) |
| sentence-transformers | Embedding model |
| qdrant-client | Vector database client |
| pdfplumber | PDF text extraction |
| scikit-learn / xgboost / lightgbm | ML forecasting |

## Testing

```bash
pytest
```

Tests run with `asyncio_mode = auto` and expect a live database connection for integration tests.
