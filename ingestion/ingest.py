from pathlib import Path
from uuid import uuid4

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from config import settings
from database import get_pool
from ingestion.cleaner import clean_text
from ingestion.chunker import chunk_text
from ingestion.embedder import embed_texts
from ingestion.pdf_loader import load_pdf


_COLLECTION_NAME = "report_chunks"


def _get_qdrant() -> QdrantClient:
    return QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key or None,
    )


async def _ensure_collection(client: QdrantClient) -> None:
    collections = client.get_collections().collections
    if not any(c.name == _COLLECTION_NAME for c in collections):
        client.create_collection(
            collection_name=_COLLECTION_NAME,
            vectors_config=VectorParams(size=384, distance=Distance.COSINE),
        )


async def ingest_report(report_id: str, pdf_path: str | Path) -> int:
    raw = load_pdf(pdf_path)
    cleaned = clean_text(raw)
    chunks = chunk_text(cleaned)
    if not chunks:
        return 0

    embeddings = embed_texts(chunks)

    qdrant = _get_qdrant()
    await _ensure_collection(qdrant)

    points: list[PointStruct] = []
    db_rows: list[tuple[str, str, int, str, str]] = []

    for i, (chunk, emb) in enumerate(zip(chunks, embeddings, strict=True)):
        point_id = str(uuid4())
        points.append(
            PointStruct(
                id=point_id,
                vector=emb.tolist(),
                payload={"report_id": report_id, "chunk_index": i, "chunk_text": chunk},
            )
        )
        db_rows.append((point_id, report_id, i, chunk))

    qdrant.upsert(collection_name=_COLLECTION_NAME, points=points)

    pool = await get_pool()
    async with pool.acquire() as conn:
        await conn.executemany(
            """
            INSERT INTO report_embeddings (embedding_id, report_id, chunk_index, chunk_text)
            VALUES ($1, $2, $3, $4)
            """,
            db_rows,
        )

    return len(chunks)
