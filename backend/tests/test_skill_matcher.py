"""Skill matcher tests — embeddings and LLM calls are both mocked.

Controlled numpy vectors are built so that cosine similarities are exact:
  v0 = [1, 0, 0, ...]          (base direction)
  v_sim(s) = [s, √(1-s²), 0, ...]  → cosine sim with v0 equals s
"""

from unittest.mock import AsyncMock, patch

import numpy as np
import pytest

from app.models.embedding import SkillMatchResult
from app.services.skill_matcher import match_skills

DIM = 8  # vector dimension used in all tests


def _unit(direction: int) -> np.ndarray:
    v = np.zeros(DIM)
    v[direction] = 1.0
    return v


def _angled(base_direction: int, cos_sim: float) -> np.ndarray:
    """Unit vector with cosine similarity `cos_sim` to _unit(base_direction)."""
    v = np.zeros(DIM)
    v[base_direction] = cos_sim
    v[base_direction + 1] = np.sqrt(max(0.0, 1.0 - cos_sim ** 2))
    return v


def _vecs(*rows: np.ndarray) -> np.ndarray:
    return np.array(rows)


# ---------------------------------------------------------------------------
# Auto-match (similarity >= 0.75)
# ---------------------------------------------------------------------------

class TestAutoMatch:
    async def test_high_similarity_auto_matched(self):
        """Similarity 0.90 ≥ 0.75 → matched without LLM."""
        jd_vecs = _vecs(_unit(0))
        res_vecs = _vecs(_angled(0, 0.90))

        with patch("app.services.skill_matcher.embed", new_callable=AsyncMock) as mock_embed, \
             patch("app.services.skill_matcher.call_with_tool", new_callable=AsyncMock) as mock_llm:
            mock_embed.side_effect = [jd_vecs, res_vecs]
            result = await match_skills(
                jd_skills=["Python"],
                resume_skills=["Python developer"],
                auto_threshold=0.75,
                llm_threshold=0.65,
            )

        assert len(result.matched) == 1
        assert result.matched[0].jd_skill == "Python"
        assert result.matched[0].confirmed_by_llm is False
        mock_llm.assert_not_called()

    async def test_exact_match_auto_matched(self):
        """Identical embedding vectors (sim=1.0) → auto-matched."""
        v = _unit(0)
        jd_vecs = _vecs(v)
        res_vecs = _vecs(v.copy())

        with patch("app.services.skill_matcher.embed", new_callable=AsyncMock) as mock_embed:
            mock_embed.side_effect = [jd_vecs, res_vecs]
            result = await match_skills(["Docker"], ["Docker"], auto_threshold=0.75, llm_threshold=0.65)

        assert result.matched[0].matched is True
        assert result.matched[0].confirmed_by_llm is False


# ---------------------------------------------------------------------------
# LLM confirmation (llm_threshold <= similarity < auto_threshold)
# ---------------------------------------------------------------------------

class TestLlmConfirmation:
    async def test_borderline_pair_sent_to_llm_and_confirmed(self):
        """Similarity 0.70 falls in [0.65, 0.75) → LLM called and returns True."""
        jd_vecs = _vecs(_unit(0))
        res_vecs = _vecs(_angled(0, 0.70))

        with patch("app.services.skill_matcher.embed", new_callable=AsyncMock) as mock_embed, \
             patch("app.services.skill_matcher.call_with_tool", new_callable=AsyncMock) as mock_llm:
            mock_embed.side_effect = [jd_vecs, res_vecs]
            mock_llm.return_value = {"confirmations": [True]}
            result = await match_skills(
                ["JS"], ["JavaScript"], auto_threshold=0.75, llm_threshold=0.65
            )

        assert result.matched[0].jd_skill == "JS"
        assert result.matched[0].confirmed_by_llm is True
        mock_llm.assert_called_once()

    async def test_borderline_pair_rejected_by_llm(self):
        """Similarity 0.70 → LLM called and returns False → not matched."""
        jd_vecs = _vecs(_unit(0))
        res_vecs = _vecs(_angled(0, 0.70))

        with patch("app.services.skill_matcher.embed", new_callable=AsyncMock) as mock_embed, \
             patch("app.services.skill_matcher.call_with_tool", new_callable=AsyncMock) as mock_llm:
            mock_embed.side_effect = [jd_vecs, res_vecs]
            mock_llm.return_value = {"confirmations": [False]}
            result = await match_skills(
                ["React"], ["Redux"], auto_threshold=0.75, llm_threshold=0.65
            )

        assert len(result.matched) == 0
        assert result.matched == []

    async def test_js_javascript_confirmed_by_llm(self):
        """JS / JavaScript: borderline embedding → LLM approves the match."""
        jd_vecs = _vecs(_unit(0))
        res_vecs = _vecs(_angled(0, 0.68))  # borderline

        with patch("app.services.skill_matcher.embed", new_callable=AsyncMock) as mock_embed, \
             patch("app.services.skill_matcher.call_with_tool", new_callable=AsyncMock) as mock_llm:
            mock_embed.side_effect = [jd_vecs, res_vecs]
            mock_llm.return_value = {"confirmations": [True]}
            result = await match_skills(
                ["JS"], ["JavaScript"], auto_threshold=0.75, llm_threshold=0.65
            )

        assert len(result.matched) == 1
        assert result.matched[0].confirmed_by_llm is True

    async def test_k8s_kubernetes_confirmed_by_llm(self):
        """K8s / Kubernetes: borderline embedding → LLM approves the match."""
        jd_vecs = _vecs(_unit(2))
        res_vecs = _vecs(_angled(2, 0.66))

        with patch("app.services.skill_matcher.embed", new_callable=AsyncMock) as mock_embed, \
             patch("app.services.skill_matcher.call_with_tool", new_callable=AsyncMock) as mock_llm:
            mock_embed.side_effect = [jd_vecs, res_vecs]
            mock_llm.return_value = {"confirmations": [True]}
            result = await match_skills(
                ["K8s"], ["Kubernetes"], auto_threshold=0.75, llm_threshold=0.65
            )

        assert len(result.matched) == 1
        assert result.matched[0].confirmed_by_llm is True

    async def test_multiple_borderline_batched_in_single_llm_call(self):
        """Two borderline pairs → single LLM call with two confirmations."""
        jd_vecs = _vecs(_unit(0), _unit(2))
        res_vecs = _vecs(_angled(0, 0.70), _angled(2, 0.68))

        with patch("app.services.skill_matcher.embed", new_callable=AsyncMock) as mock_embed, \
             patch("app.services.skill_matcher.call_with_tool", new_callable=AsyncMock) as mock_llm:
            mock_embed.side_effect = [jd_vecs, res_vecs]
            mock_llm.return_value = {"confirmations": [True, False]}
            result = await match_skills(
                ["JS", "K8s"], ["JavaScript", "Orchestration"],
                auto_threshold=0.75, llm_threshold=0.65,
            )

        mock_llm.assert_called_once()
        assert len(result.matched) == 1      # only JS confirmed
        assert len(result.unmatched_jd_skills) == 1   # K8s rejected


# ---------------------------------------------------------------------------
# Below threshold — no match
# ---------------------------------------------------------------------------

class TestNoMatch:
    async def test_low_similarity_not_matched(self):
        """Similarity 0.30 < 0.65 → no match, LLM not called."""
        jd_vecs = _vecs(_unit(0))
        res_vecs = _vecs(_angled(0, 0.30))

        with patch("app.services.skill_matcher.embed", new_callable=AsyncMock) as mock_embed, \
             patch("app.services.skill_matcher.call_with_tool", new_callable=AsyncMock) as mock_llm:
            mock_embed.side_effect = [jd_vecs, res_vecs]
            result = await match_skills(
                ["Python"], ["Java"], auto_threshold=0.75, llm_threshold=0.65
            )

        assert len(result.matched) == 0
        assert "Python" in result.unmatched_jd_skills
        mock_llm.assert_not_called()

    async def test_unrelated_skills_not_matched(self):
        jd_vecs = _vecs(_unit(0))
        res_vecs = _vecs(_unit(4))  # orthogonal → sim = 0

        with patch("app.services.skill_matcher.embed", new_callable=AsyncMock) as mock_embed, \
             patch("app.services.skill_matcher.call_with_tool", new_callable=AsyncMock) as mock_llm:
            mock_embed.side_effect = [jd_vecs, res_vecs]
            result = await match_skills(
                ["Python"], ["Chef"], auto_threshold=0.75, llm_threshold=0.65
            )

        assert result.matched == []
        mock_llm.assert_not_called()


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    async def test_empty_jd_skills_returns_empty(self):
        result = await match_skills([], ["Python", "Java"])
        assert result == SkillMatchResult(matched=[], unmatched_jd_skills=[], match_details=[])

    async def test_empty_resume_skills_all_unmatched(self):
        result = await match_skills(["Python", "Docker"], [])
        assert result.matched == []
        assert set(result.unmatched_jd_skills) == {"Python", "Docker"}

    async def test_match_details_contains_all_jd_skills(self):
        """match_details must have one entry per JD skill regardless of outcome."""
        jd_vecs = _vecs(_unit(0), _unit(2))
        res_vecs = _vecs(_angled(0, 0.90), _angled(2, 0.30))

        with patch("app.services.skill_matcher.embed", new_callable=AsyncMock) as mock_embed:
            mock_embed.side_effect = [jd_vecs, res_vecs]
            result = await match_skills(
                ["Python", "Haskell"], ["Python dev", "COBOL"],
                auto_threshold=0.75, llm_threshold=0.65,
            )

        assert len(result.match_details) == 2  # one per JD skill

    async def test_llm_short_response_padded_with_false(self):
        """If LLM returns fewer confirmations than pairs, missing ones default False."""
        jd_vecs = _vecs(_unit(0), _unit(2))
        res_vecs = _vecs(_angled(0, 0.70), _angled(2, 0.68))

        with patch("app.services.skill_matcher.embed", new_callable=AsyncMock) as mock_embed, \
             patch("app.services.skill_matcher.call_with_tool", new_callable=AsyncMock) as mock_llm:
            mock_embed.side_effect = [jd_vecs, res_vecs]
            mock_llm.return_value = {"confirmations": [True]}  # only 1 for 2 pairs
            result = await match_skills(
                ["JS", "K8s"], ["JavaScript", "Kubernetes"],
                auto_threshold=0.75, llm_threshold=0.65,
            )

        # First pair confirmed True, second defaults to False
        assert len(result.matched) == 1
