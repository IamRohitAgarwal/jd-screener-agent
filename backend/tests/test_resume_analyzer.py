"""Resume analyzer tests — all LLM calls are mocked."""
from unittest.mock import AsyncMock, patch

import pytest

from app.models.resume import ResumeAnalysis
from app.services.resume_analyzer import analyze_resume, extract_candidate_name

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

_TOOL_RESPONSE = {
    "skills": ["Python", "FastAPI", "PostgreSQL", "Docker"],
    "certifications": ["AWS Certified Developer"],
    "employment_history": [
        {
            "title": "Software Engineer",
            "company": "Acme Corp",
            "start_date": "2020-03",
            "end_date": "2023-06",
            "is_current": False,
            "role_type": "permanent",
        },
        {
            "title": "Senior Engineer",
            "company": "Beta Inc",
            "start_date": "2023-09",
            "end_date": None,
            "is_current": True,
            "role_type": "permanent",
        },
    ],
    "extraction_confidence": "high",
    "low_confidence_reasons": [],
}


# ---------------------------------------------------------------------------
# analyze_resume
# ---------------------------------------------------------------------------

class TestAnalyzeResume:
    async def test_returns_resume_analysis_instance(self):
        with patch(
            "app.services.resume_analyzer.call_with_tool", new_callable=AsyncMock
        ) as mock:
            mock.return_value = dict(_TOOL_RESPONSE)
            result = await analyze_resume("Python developer with 3 years experience")
        assert isinstance(result, ResumeAnalysis)

    async def test_skills_extracted(self):
        with patch(
            "app.services.resume_analyzer.call_with_tool", new_callable=AsyncMock
        ) as mock:
            mock.return_value = dict(_TOOL_RESPONSE)
            result = await analyze_resume("some masked text")
        assert "Python" in result.skills
        assert "FastAPI" in result.skills

    async def test_employment_history_parsed(self):
        with patch(
            "app.services.resume_analyzer.call_with_tool", new_callable=AsyncMock
        ) as mock:
            mock.return_value = dict(_TOOL_RESPONSE)
            result = await analyze_resume("some masked text")
        assert len(result.employment_history) == 2
        assert result.employment_history[0].title == "Software Engineer"
        assert result.employment_history[1].is_current is True

    async def test_high_confidence_reported(self):
        with patch(
            "app.services.resume_analyzer.call_with_tool", new_callable=AsyncMock
        ) as mock:
            mock.return_value = dict(_TOOL_RESPONSE)
            result = await analyze_resume("some masked text")
        assert result.extraction_confidence == "high"
        assert result.low_confidence_reasons == []

    async def test_low_confidence_preserved(self):
        low_conf_response = {
            **_TOOL_RESPONSE,
            "extraction_confidence": "low",
            "low_confidence_reasons": ["Employment dates unclear", "Skills section absent"],
        }
        with patch(
            "app.services.resume_analyzer.call_with_tool", new_callable=AsyncMock
        ) as mock:
            mock.return_value = low_conf_response
            result = await analyze_resume("sparse resume text")
        assert result.extraction_confidence == "low"
        assert len(result.low_confidence_reasons) == 2

    async def test_resume_text_isolated_in_xml_block(self):
        with patch(
            "app.services.resume_analyzer.call_with_tool", new_callable=AsyncMock
        ) as mock:
            mock.return_value = dict(_TOOL_RESPONSE)
            await analyze_resume("Python developer 5 years")
        user_msg = mock.call_args.kwargs["messages"][0]["content"]
        assert "<RESUME_DATA>" in user_msg
        assert "</RESUME_DATA>" in user_msg

    async def test_empty_employment_history_allowed(self):
        empty_hist = {**_TOOL_RESPONSE, "employment_history": []}
        with patch(
            "app.services.resume_analyzer.call_with_tool", new_callable=AsyncMock
        ) as mock:
            mock.return_value = empty_hist
            result = await analyze_resume("Fresh graduate resume")
        assert result.employment_history == []

    async def test_date_validation_rejects_bad_format(self):
        bad_dates = {
            **_TOOL_RESPONSE,
            "employment_history": [
                {
                    "title": "Dev",
                    "company": "X",
                    "start_date": "March 2020",  # invalid format
                    "end_date": None,
                    "is_current": True,
                    "role_type": "permanent",
                }
            ],
        }
        with patch(
            "app.services.resume_analyzer.call_with_tool", new_callable=AsyncMock
        ) as mock:
            mock.return_value = bad_dates
            with pytest.raises(Exception):  # Pydantic ValidationError
                await analyze_resume("some text")


# ---------------------------------------------------------------------------
# extract_candidate_name
# ---------------------------------------------------------------------------

class TestExtractCandidateName:
    async def test_returns_name_from_llm(self):
        with patch(
            "app.services.resume_analyzer.call_for_text", new_callable=AsyncMock
        ) as mock:
            mock.return_value = "Alice Johnson"
            name = await extract_candidate_name("Alice Johnson\nSoftware Engineer")
        assert name == "Alice Johnson"

    async def test_returns_none_for_unknown(self):
        with patch(
            "app.services.resume_analyzer.call_for_text", new_callable=AsyncMock
        ) as mock:
            mock.return_value = "UNKNOWN"
            name = await extract_candidate_name("Resume with no name")
        assert name is None

    async def test_returns_none_for_empty_response(self):
        with patch(
            "app.services.resume_analyzer.call_for_text", new_callable=AsyncMock
        ) as mock:
            mock.return_value = ""
            name = await extract_candidate_name("some text")
        assert name is None

    async def test_only_excerpt_sent_to_llm(self):
        """Only the first 2000 chars of the raw text should be sent."""
        long_text = "John Doe\n" + "x" * 5000
        with patch(
            "app.services.resume_analyzer.call_for_text", new_callable=AsyncMock
        ) as mock:
            mock.return_value = "John Doe"
            await extract_candidate_name(long_text)
        user_content = mock.call_args.kwargs["messages"][0]["content"]
        # The content passed must not contain the full 5000-char filler
        assert len(user_content) < 3000
