"""Embedding service tests — uses the real sentence-transformers model.

The model (~80 MB) is downloaded automatically to the HuggingFace cache on
first run and reused on subsequent runs. This makes the first run slower.
"""

import numpy as np
import pytest

from app.services.embeddings import (
    ResumeIndex,
    cosine_similarity_matrix,
    embed,
    semantic_score,
)


class TestEmbed:
    async def test_returns_numpy_array(self):
        vectors = await embed(["Python developer"])
        assert isinstance(vectors, np.ndarray)

    async def test_shape_matches_input_length(self):
        texts = ["Python", "JavaScript", "Kubernetes"]
        vectors = await embed(texts)
        assert vectors.shape[0] == 3

    async def test_vectors_are_unit_normalised(self):
        vectors = await embed(["hello world", "software engineer"])
        norms = np.linalg.norm(vectors, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-5)

    async def test_empty_list_raises(self):
        with pytest.raises(ValueError):
            await embed([])

    async def test_identical_texts_similarity_near_one(self):
        text = "Senior Python Developer with FastAPI experience"
        vectors = await embed([text, text])
        sim = float(vectors[0] @ vectors[1])
        assert sim > 0.99

    async def test_similar_texts_higher_sim_than_dissimilar(self):
        """'Python developer' should be closer to 'Python engineer' than to 'Chef recipe'."""
        texts = ["Python developer", "Python engineer", "Chef recipe cooking"]
        vecs = await embed(texts)
        sim_similar = float(vecs[0] @ vecs[1])
        sim_dissimilar = float(vecs[0] @ vecs[2])
        assert sim_similar > sim_dissimilar

    async def test_tech_synonyms_higher_sim_than_unrelated(self):
        """ReactJS should embed closer to React than to PostgreSQL."""
        texts = ["ReactJS", "React", "PostgreSQL"]
        vecs = await embed(texts)
        sim_synonym = float(vecs[0] @ vecs[1])
        sim_unrelated = float(vecs[0] @ vecs[2])
        assert sim_synonym > sim_unrelated


class TestCosineMatrix:
    async def test_shape(self):
        a = await embed(["Python", "Java"])
        b = await embed(["Go", "Rust", "C++"])
        mat = cosine_similarity_matrix(a, b)
        assert mat.shape == (2, 3)

    async def test_self_similarity_is_one(self):
        vecs = await embed(["Docker", "Kubernetes"])
        mat = cosine_similarity_matrix(vecs, vecs)
        assert abs(mat[0, 0] - 1.0) < 1e-5
        assert abs(mat[1, 1] - 1.0) < 1e-5

    def test_clipped_to_valid_range(self):
        # Slightly out-of-range due to floating point → must be clipped
        a = np.array([[1.0, 0.0]])
        b = np.array([[1.0 + 1e-7, 0.0]])
        b = b / np.linalg.norm(b)
        mat = cosine_similarity_matrix(a, b)
        assert mat[0, 0] <= 1.0


class TestSemanticScore:
    async def test_returns_float_in_unit_range(self):
        score = await semantic_score("React frontend developer", "JavaScript UI engineer")
        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0

    async def test_identical_texts_score_near_one(self):
        score = await semantic_score("Machine learning engineer", "Machine learning engineer")
        assert score > 0.99

    async def test_unrelated_texts_score_lower_than_similar(self):
        sim = await semantic_score("Python web development", "FastAPI backend Python")
        dissim = await semantic_score("Python web development", "Pastry chef baking bread")
        assert sim > dissim


class TestResumeIndex:
    async def test_add_and_search(self):
        vecs = await embed(["Python developer", "Java developer", "React developer"])
        dim = vecs.shape[1]
        index = ResumeIndex(dimension=dim)

        index.add("resume-python", vecs[0])
        index.add("resume-java", vecs[1])
        index.add("resume-react", vecs[2])

        assert index.size == 3

        # Query with Python-like vector → Python resume should rank first
        query = await embed(["Python engineer"])
        results = index.search(query[0], k=3)
        assert len(results) == 3
        assert results[0][0] == "resume-python"

    async def test_search_empty_index_returns_empty(self):
        vecs = await embed(["test"])
        index = ResumeIndex(dimension=vecs.shape[1])
        results = index.search(vecs[0], k=5)
        assert results == []

    async def test_k_capped_at_index_size(self):
        vecs = await embed(["A", "B"])
        index = ResumeIndex(dimension=vecs.shape[1])
        index.add("r1", vecs[0])
        results = index.search(vecs[0], k=100)
        assert len(results) == 1  # only 1 item in index

    async def test_scores_descending(self):
        vecs = await embed(["Python", "JavaScript", "Docker"])
        index = ResumeIndex(dimension=vecs.shape[1])
        for i, v in enumerate(vecs):
            index.add(f"r{i}", v)
        query = await embed(["Python developer"])
        results = index.search(query[0], k=3)
        scores = [s for _, s in results]
        assert scores == sorted(scores, reverse=True)
