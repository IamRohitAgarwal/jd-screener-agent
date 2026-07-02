"""Local embedding service using sentence-transformers.

The model is loaded once at first call and cached for the process lifetime.
Encoding runs in a thread executor so it does not block the async event loop.
"""

import asyncio

import numpy as np
from sentence_transformers import SentenceTransformer

from app.core.config import settings

_model: SentenceTransformer | None = None


def get_model() -> SentenceTransformer:
    """Return the cached SentenceTransformer, loading it on first call."""
    global _model
    if _model is None:
        _model = SentenceTransformer(settings.embedding_model)
    return _model


async def embed(texts: list[str]) -> np.ndarray:
    """Embed a list of texts and return L2-normalised vectors (shape [n, d]).

    Normalised vectors allow cosine similarity via plain dot product.
    Runs in a thread executor to avoid blocking the event loop.
    """
    if not texts:
        raise ValueError("texts list must not be empty")
    model = get_model()
    return await asyncio.to_thread(
        model.encode,
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )


def cosine_similarity_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return cosine similarity between every pair (a[i], b[j]).

    Requires L2-normalised inputs (inner product = cosine similarity).
    Result is clipped to [-1, 1] to guard against floating-point drift.
    Shape: (len(a), len(b)).
    """
    return (a @ b.T).clip(-1.0, 1.0)


async def semantic_score(text1: str, text2: str) -> float:
    """Cosine similarity between two texts, scaled to [0.0, 1.0]."""
    vecs = await embed([text1, text2])
    raw = float(cosine_similarity_matrix(vecs[:1], vecs[1:])[0, 0])
    return max(0.0, min(1.0, raw))


# ---------------------------------------------------------------------------
# FAISS resume index (for multi-resume similarity lookups)
# ---------------------------------------------------------------------------

class ResumeIndex:
    """FAISS flat inner-product index over L2-normalised resume embeddings.

    On unit vectors, inner product equals cosine similarity, so IndexFlatIP
    returns cosine similarities directly.
    """

    def __init__(self, dimension: int) -> None:
        import faiss

        self._index = faiss.IndexFlatIP(dimension)
        self._ids: list[str] = []

    def add(self, resume_id: str, vector: np.ndarray) -> None:
        """Add a single L2-normalised embedding with its identifier."""
        self._index.add(vector.reshape(1, -1).astype(np.float32))
        self._ids.append(resume_id)

    def search(self, query: np.ndarray, k: int = 10) -> list[tuple[str, float]]:
        """Return up to k (resume_id, cosine_similarity) pairs, highest first."""
        if self._index.ntotal == 0:
            return []
        k = min(k, self._index.ntotal)
        scores, indices = self._index.search(
            query.reshape(1, -1).astype(np.float32), k
        )
        return [
            (self._ids[idx], float(scores[0][i]))
            for i, idx in enumerate(indices[0])
            if idx >= 0
        ]

    @property
    def size(self) -> int:
        return self._index.ntotal
