from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.chat import router as chat_router
from api.compare import router as compare_router
from api.summarize import router as summarize_router
from config import settings
from database import init_db, close_db
from ml.router import router as ml_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    yield
    await close_db()


app = FastAPI(
    title="KMIP AI Service",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(summarize_router)
app.include_router(chat_router)
app.include_router(compare_router)
app.include_router(ml_router)


@app.get("/api/v1/health")
async def health():
    return {"status": "ok", "environment": settings.environment}
