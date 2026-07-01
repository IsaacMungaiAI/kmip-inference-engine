from qdrant_client import QdrantClient, models

from config import settings
from ingestion.embedder import embed_texts

_COLLECTION_NAME = "report_chunks"


def _get_qdrant() -> QdrantClient:
    return QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key or None,
    )


async def retrieve_chunks(
    question: str,
    company_id: str | None = None,
    top_k: int = 10,
) -> list[dict]:
    client = _get_qdrant()
    query_vector = embed_texts([question])[0]

    query_filter = None
    if company_id:
        query_filter = models.Filter(
            must=[models.FieldCondition(key="report_id", match=models.MatchValue(value=company_id))]
        )

    results = client.search(
        collection_name=_COLLECTION_NAME,
        query_vector=query_vector.tolist(),
        limit=top_k,
        query_filter=query_filter,
    )

    return [
        {
            "chunk_text": hit.payload["chunk_text"],
            "chunk_index": hit.payload["chunk_index"],
            "report_id": hit.payload["report_id"],
            "score": hit.score,
        }
        for hit in results
    ]
