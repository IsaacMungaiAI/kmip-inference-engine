import numpy as np
from sentence_transformers import SentenceTransformer

from config import settings


_model: SentenceTransformer | None = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(settings.embedding_model_name)
    return _model


def embed_texts(texts: list[str]) -> list[np.ndarray]:
    model = _get_model()
    embeddings = model.encode(texts, show_progress_bar=False)
    return [emb for emb in embeddings]
