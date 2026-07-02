"""JD analyzer tests — all LLM calls are mocked."""
from unittest.mock import AsyncMock, patch

import pytest

from app.models.jd import CategoryWeights, JDAnalysis, SkillEntry, _normalize
from app.services.jd_analyzer import analyze_jd, sanitize_for_llm

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_TOOL_RESPONSE_BASE = {
    "primary_skills": [
        {"skill": "Python", "weight": 6},
        {"skill": "FastAPI", "weight": 4},
    ],
    "secondary_skills": [
        {"skill": "Docker", "weight": 3},
        {"skill": "Redis", "weight": 1},
    ],
    "certifications": ["AWS Certified Developer"],
    "required_experience_years": 5.0,
    "role_domain_context": "Backend Python web development",
    "category_weights": {
        "primary_skills": 30,
        "secondary_skills": 20,
        "certifications": 10,
        "experience": 20,
        "job_stability": 10,
        "semantic_match": 10,
    },
}


# ---------------------------------------------------------------------------
# _normalize helper
# ---------------------------------------------------------------------------

class TestNormalize:
    def test_already_normalized(self):
        result = _normalize([0.5, 0.3, 0.2])
        assert abs(sum(result) - 1.0) < 1e-9

    def test_unnormalized_integers(self):
        result = _normalize([30, 20, 10])
        assert abs(sum(result) - 1.0) < 1e-9
        assert abs(result[0] - 0.5) < 1e-9   # 30/60
        assert abs(result[1] - 1/3) < 1e-9   # 20/60

    def test_all_zeros_returns_equal_weights(self):
        result = _normalize([0.0, 0.0, 0.0])
        assert abs(sum(result) - 1.0) < 1e-9
        for v in result:
            assert abs(v - 1 / 3) < 1e-9

    def test_empty_list(self):
        assert _normalize([]) == []

    def test_single_value(self):
        result = _normalize([42.0])
        assert result == [1.0]


# ---------------------------------------------------------------------------
# JDAnalysis model — normalization via model_validator
# ---------------------------------------------------------------------------

class TestJDAnalysisNormalization:
    def _make_analysis(self, **overrides) -> JDAnalysis:
        data = {**_TOOL_RESPONSE_BASE, **overrides}
        return JDAnalysis(**data)

    def test_category_weights_sum_to_one(self):
        analysis = self._make_analysis()
        cw = analysis.category_weights
        total = sum(cw.as_list())
        assert abs(total - 1.0) < 1e-9

    def test_primary_skill_weights_sum_to_one(self):
        analysis = self._make_analysis()
        total = sum(s.weight for s in analysis.primary_skills)
        assert abs(total - 1.0) < 1e-9

    def test_secondary_skill_weights_sum_to_one(self):
        analysis = self._make_analysis()
        total = sum(s.weight for s in analysis.secondary_skills)
        assert abs(total - 1.0) < 1e-9

    def test_proportions_preserved_after_normalization(self):
        analysis = self._make_analysis()
        # Python weight was 6, FastAPI was 4 → ratio should be 0.6 / 0.4
        skills = {s.skill: s.weight for s in analysis.primary_skills}
        assert abs(skills["Python"] - 0.6) < 1e-9
        assert abs(skills["FastAPI"] - 0.4) < 1e-9

    def test_all_zero_category_weights_become_equal(self):
        analysis = self._make_analysis(
            category_weights={k: 0 for k in ["primary_skills", "secondary_skills", "certifications", "experience", "job_stability", "semantic_match"]}
        )
        for v in analysis.category_weights.as_list():
            assert abs(v - 1 / 6) < 1e-9

    def test_all_zero_skill_weights_become_equal(self):
        analysis = self._make_analysis(
            primary_skills=[{"skill": "A", "weight": 0}, {"skill": "B", "weight": 0}]
        )
        for s in analysis.primary_skills:
            assert abs(s.weight - 0.5) < 1e-9

    def test_empty_secondary_skills_allowed(self):
        analysis = self._make_analysis(secondary_skills=[])
        assert analysis.secondary_skills == []

    def test_required_experience_years_none(self):
        analysis = self._make_analysis(required_experience_years=None)
        assert analysis.required_experience_years is None

    def test_certifications_preserved(self):
        analysis = self._make_analysis()
        assert "AWS Certified Developer" in analysis.certifications


# ---------------------------------------------------------------------------
# analyze_jd — end-to-end with mocked LLM
# ---------------------------------------------------------------------------

class TestAnalyzeJd:
    async def test_returns_jd_analysis_instance(self):
        with patch("app.services.jd_analyzer.call_with_tool", new_callable=AsyncMock) as mock:
            mock.return_value = dict(_TOOL_RESPONSE_BASE)
            result = await analyze_jd("Looking for a Python developer with FastAPI experience")
        assert isinstance(result, JDAnalysis)

    async def test_weights_normalized_from_llm_response(self):
        """LLM returns integers; post-processing must normalize them."""
        with patch("app.services.jd_analyzer.call_with_tool", new_callable=AsyncMock) as mock:
            mock.return_value = dict(_TOOL_RESPONSE_BASE)
            result = await analyze_jd("Python developer role")
        total_cat = sum(result.category_weights.as_list())
        assert abs(total_cat - 1.0) < 1e-9

    async def test_sanitized_text_passed_to_llm(self):
        """Injection chars in JD must be stripped before reaching the LLM."""
        injected_jd = "Python developer\x00 required​ 5 years​ experience"
        with patch("app.services.jd_analyzer.call_with_tool", new_callable=AsyncMock) as mock:
            mock.return_value = dict(_TOOL_RESPONSE_BASE)
            await analyze_jd(injected_jd)
        call_args = mock.call_args
        user_content = call_args.kwargs["messages"][0]["content"]
        assert "\x00" not in user_content
        assert "​" not in user_content

    async def test_jd_text_isolated_in_xml_block(self):
        """JD text must appear inside <JD_DATA> tags, not in instructions."""
        jd = "We need a Python developer"
        with patch("app.services.jd_analyzer.call_with_tool", new_callable=AsyncMock) as mock:
            mock.return_value = dict(_TOOL_RESPONSE_BASE)
            await analyze_jd(jd)
        user_content = mock.call_args.kwargs["messages"][0]["content"]
        assert "<JD_DATA>" in user_content
        assert "</JD_DATA>" in user_content
        # JD text should be between the tags
        start = user_content.index("<JD_DATA>") + len("<JD_DATA>")
        end = user_content.index("</JD_DATA>")
        assert jd in user_content[start:end]


# ---------------------------------------------------------------------------
# sanitize_for_llm
# ---------------------------------------------------------------------------

class TestSanitizeForLlm:
    def test_strips_null_bytes(self):
        assert "\x00" not in sanitize_for_llm("hello\x00world")

    def test_strips_zero_width_chars(self):
        result = sanitize_for_llm("hello​world‌‍﻿")
        assert "​" not in result
        assert "‌" not in result
        assert "‍" not in result
        assert "﻿" not in result

    def test_strips_control_characters(self):
        result = sanitize_for_llm("hello\x07world\x1fend")
        assert "\x07" not in result
        assert "\x1f" not in result

    def test_preserves_normal_whitespace(self):
        text = "line one\nline two\n\nline four"
        result = sanitize_for_llm(text)
        assert "line one" in result
        assert "line two" in result
        assert "line four" in result

    def test_collapses_excess_newlines(self):
        text = "part one\n\n\n\n\npart two"
        result = sanitize_for_llm(text)
        assert "\n\n\n" not in result

    def test_normal_jd_text_unchanged(self):
        jd = "We are looking for a Senior Python Developer with 5+ years of experience."
        assert sanitize_for_llm(jd) == jd
