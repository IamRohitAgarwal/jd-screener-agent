"""Pipeline integration tests — all LLM and embedding services are mocked.

Each test calls run_pipeline() directly with a custom session_factory backed by
the shared in-memory SQLite engine from conftest. This avoids the complication
of waiting for background tasks and keeps tests deterministic.
"""

import io
import uuid
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, patch

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.db.models import Candidate, Run
from app.models.embedding import SkillMatchDetail, SkillMatchResult
from app.models.jd import CategoryWeights, JDAnalysis, SkillEntry
from app.models.resume import EmploymentEntry, ResumeAnalysis
from app.services.pipeline import run_pipeline


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_docx(text: str) -> bytes:
    from docx import Document

    doc = Document()
    doc.add_paragraph(text)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _jd() -> JDAnalysis:
    return JDAnalysis(
        primary_skills=[SkillEntry(skill="Python", weight=3), SkillEntry(skill="FastAPI", weight=2)],
        secondary_skills=[SkillEntry(skill="Docker", weight=1)],
        certifications=[],
        required_experience_years=3.0,
        role_domain_context="Python backend development",
        category_weights=CategoryWeights(
            primary_skills=30, secondary_skills=20, certifications=10,
            experience=20, job_stability=10, semantic_match=10,
        ),
    )


def _resume(confidence: str = "high") -> ResumeAnalysis:
    return ResumeAnalysis(
        skills=["Python", "FastAPI", "Docker"],
        certifications=[],
        employment_history=[
            EmploymentEntry(
                title="Software Engineer",
                company="Acme",
                start_date="2020-01",
                end_date="2023-01",
                is_current=False,
                role_type="permanent",
            ),
            EmploymentEntry(
                title="Junior Dev",
                company="StartupCo",
                start_date="2018-01",
                end_date="2020-01",
                is_current=False,
                role_type="permanent",
            ),
        ],
        extraction_confidence=confidence,
        low_confidence_reasons=[] if confidence == "high" else ["Dates ambiguous"],
    )


def _all_matched() -> SkillMatchResult:
    d = SkillMatchDetail(jd_skill="Python", resume_skill="Python", similarity=0.99, matched=True)
    return SkillMatchResult(matched=[d], unmatched_jd_skills=[], match_details=[d])


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
async def sf(db_engine):
    """Session factory backed by the test in-memory SQLite engine."""
    return async_sessionmaker(db_engine, expire_on_commit=False)


@pytest.fixture
async def run_with_resume(sf, tmp_path):
    """One Run + one Candidate with a real DOCX file on disk."""
    docx_bytes = _make_docx(
        "Jane Smith\nSoftware Engineer\nSkills: Python FastAPI Docker\n3 years experience"
    )
    resume_path = tmp_path / "jane_smith.docx"
    resume_path.write_bytes(docx_bytes)

    async with sf() as db:
        run = Run(
            jd_text="We need a Python backend developer with 3 years experience.",
            status="pending",
        )
        db.add(run)
        await db.flush()

        candidate = Candidate(
            run_id=run.id,
            filename="jane_smith.docx",
            file_path=str(resume_path),
        )
        db.add(candidate)
        await db.commit()
        return run.id, candidate.id


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestRunPipeline:
    async def test_status_transitions_to_completed(self, run_with_resume, sf):
        run_id, _ = run_with_resume
        jd, resume = _jd(), _resume()

        with patch("app.services.pipeline.analyze_jd", AsyncMock(return_value=jd)), \
             patch("app.services.pipeline.analyze_resume", AsyncMock(return_value=resume)), \
             patch("app.services.pipeline.extract_candidate_name", AsyncMock(return_value="Jane Smith")), \
             patch("app.services.pipeline.match_skills", AsyncMock(return_value=_all_matched())), \
             patch("app.services.pipeline.semantic_score", AsyncMock(return_value=0.75)), \
             patch("app.services.scorer._score_certifications", AsyncMock(return_value=(100.0, [], []))):
            await run_pipeline(run_id, session_factory=sf)

        async with sf() as db:
            run = await db.get(Run, run_id)
            assert run.status == "completed"

    async def test_candidate_scored_and_ranked(self, run_with_resume, sf):
        run_id, cand_id = run_with_resume
        jd, resume = _jd(), _resume()

        with patch("app.services.pipeline.analyze_jd", AsyncMock(return_value=jd)), \
             patch("app.services.pipeline.analyze_resume", AsyncMock(return_value=resume)), \
             patch("app.services.pipeline.extract_candidate_name", AsyncMock(return_value="Jane Smith")), \
             patch("app.services.pipeline.match_skills", AsyncMock(return_value=_all_matched())), \
             patch("app.services.pipeline.semantic_score", AsyncMock(return_value=0.75)), \
             patch("app.services.scorer._score_certifications", AsyncMock(return_value=(100.0, [], []))):
            await run_pipeline(run_id, session_factory=sf)

        async with sf() as db:
            c = await db.get(Candidate, cand_id)
            assert c.name == "Jane Smith"
            assert c.final_score is not None
            assert c.verdict in ("Strong", "Moderate", "Weak")
            assert c.rank == 1                    # only candidate → rank 1
            assert isinstance(c.breakdown_json, dict)
            assert c.low_confidence is False

    async def test_weights_stored_on_run(self, run_with_resume, sf):
        run_id, _ = run_with_resume
        jd, resume = _jd(), _resume()

        with patch("app.services.pipeline.analyze_jd", AsyncMock(return_value=jd)), \
             patch("app.services.pipeline.analyze_resume", AsyncMock(return_value=resume)), \
             patch("app.services.pipeline.extract_candidate_name", AsyncMock(return_value="Jane")), \
             patch("app.services.pipeline.match_skills", AsyncMock(return_value=_all_matched())), \
             patch("app.services.pipeline.semantic_score", AsyncMock(return_value=0.7)), \
             patch("app.services.scorer._score_certifications", AsyncMock(return_value=(100.0, [], []))):
            await run_pipeline(run_id, session_factory=sf)

        async with sf() as db:
            run = await db.get(Run, run_id)
            assert run.weights_json is not None
            assert set(run.weights_json.keys()) == {
                "primary_skills", "secondary_skills", "certifications",
                "experience", "job_stability", "semantic_match",
            }
            assert abs(sum(run.weights_json.values()) - 1.0) < 1e-6

    async def test_jd_failure_marks_run_failed(self, sf):
        async with sf() as db:
            run = Run(jd_text="Some JD", status="pending")
            db.add(run)
            await db.commit()
            run_id = run.id

        with patch("app.services.pipeline.analyze_jd", AsyncMock(side_effect=RuntimeError("LLM timeout"))):
            await run_pipeline(run_id, session_factory=sf)

        async with sf() as db:
            run = await db.get(Run, run_id)
            assert run.status == "failed"
            assert "LLM timeout" in (run.error_message or "")

    async def test_skips_candidate_with_parse_error(self, sf):
        async with sf() as db:
            run = Run(jd_text="Python developer role", status="pending")
            db.add(run)
            await db.flush()
            candidate = Candidate(
                run_id=run.id,
                filename="bad.pdf",
                parse_error="Unreadable PDF",  # pre-existing error
            )
            db.add(candidate)
            await db.commit()
            run_id = run.id
            cand_id = candidate.id

        jd = _jd()
        with patch("app.services.pipeline.analyze_jd", AsyncMock(return_value=jd)):
            await run_pipeline(run_id, session_factory=sf)

        async with sf() as db:
            run = await db.get(Run, run_id)
            assert run.status == "completed"  # not failed — batch not aborted

            c = await db.get(Candidate, cand_id)
            assert c.final_score is None       # not scored
            assert c.parse_error == "Unreadable PDF"  # original error preserved

    async def test_scoring_error_recorded_per_candidate(self, sf, tmp_path):
        """If scoring a resume raises, the error is stored on the candidate but run completes."""
        resume_path = tmp_path / "err.docx"
        resume_path.write_bytes(_make_docx("Error candidate"))

        async with sf() as db:
            run = Run(jd_text="Some JD", status="pending")
            db.add(run)
            await db.flush()
            candidate = Candidate(
                run_id=run.id,
                filename="err.docx",
                file_path=str(resume_path),
            )
            db.add(candidate)
            await db.commit()
            run_id = run.id
            cand_id = candidate.id

        jd = _jd()
        with patch("app.services.pipeline.analyze_jd", AsyncMock(return_value=jd)), \
             patch("app.services.pipeline.extract_candidate_name", AsyncMock(return_value=None)), \
             patch("app.services.pipeline.analyze_resume", AsyncMock(side_effect=RuntimeError("API error"))):
            await run_pipeline(run_id, session_factory=sf)

        async with sf() as db:
            run = await db.get(Run, run_id)
            assert run.status == "completed"

            c = await db.get(Candidate, cand_id)
            assert "API error" in (c.parse_error or "")

    async def test_nonexistent_run_id_returns_gracefully(self, sf):
        """A missing run_id should not raise — silently logged."""
        await run_pipeline(uuid.uuid4(), session_factory=sf)  # no exception

    async def test_low_confidence_flag_set_for_medium_extraction(self, sf, tmp_path):
        resume_path = tmp_path / "sparse.docx"
        resume_path.write_bytes(_make_docx("Sparse resume text"))

        async with sf() as db:
            run = Run(jd_text="Python developer", status="pending")
            db.add(run)
            await db.flush()
            candidate = Candidate(
                run_id=run.id,
                filename="sparse.docx",
                file_path=str(resume_path),
            )
            db.add(candidate)
            await db.commit()
            run_id = run.id
            cand_id = candidate.id

        jd = _jd()
        med_resume = _resume(confidence="medium")

        with patch("app.services.pipeline.analyze_jd", AsyncMock(return_value=jd)), \
             patch("app.services.pipeline.analyze_resume", AsyncMock(return_value=med_resume)), \
             patch("app.services.pipeline.extract_candidate_name", AsyncMock(return_value="Unknown Person")), \
             patch("app.services.pipeline.match_skills", AsyncMock(return_value=_all_matched())), \
             patch("app.services.pipeline.semantic_score", AsyncMock(return_value=0.5)), \
             patch("app.services.scorer._score_certifications", AsyncMock(return_value=(100.0, [], []))):
            await run_pipeline(run_id, session_factory=sf)

        async with sf() as db:
            c = await db.get(Candidate, cand_id)
            assert c.low_confidence is True

    async def test_two_candidates_get_distinct_ranks(self, sf, tmp_path):
        path1 = tmp_path / "alice.docx"
        path2 = tmp_path / "bob.docx"
        path1.write_bytes(_make_docx("Alice - Python FastAPI 5 years"))
        path2.write_bytes(_make_docx("Bob - Python Docker 2 years"))

        async with sf() as db:
            run = Run(jd_text="Python backend developer needed", status="pending")
            db.add(run)
            await db.flush()
            c1 = Candidate(run_id=run.id, filename="alice.docx", file_path=str(path1))
            c2 = Candidate(run_id=run.id, filename="bob.docx", file_path=str(path2))
            db.add_all([c1, c2])
            await db.commit()
            run_id = run.id
            c1_id, c2_id = c1.id, c2.id

        jd, resume = _jd(), _resume()

        with patch("app.services.pipeline.analyze_jd", AsyncMock(return_value=jd)), \
             patch("app.services.pipeline.analyze_resume", AsyncMock(return_value=resume)), \
             patch("app.services.pipeline.extract_candidate_name", AsyncMock(return_value="Alice")), \
             patch("app.services.pipeline.match_skills", AsyncMock(return_value=_all_matched())), \
             patch("app.services.pipeline.semantic_score", AsyncMock(return_value=0.75)), \
             patch("app.services.scorer._score_certifications", AsyncMock(return_value=(100.0, [], []))):
            await run_pipeline(run_id, session_factory=sf)

        async with sf() as db:
            r1 = await db.get(Candidate, c1_id)
            r2 = await db.get(Candidate, c2_id)
            assert {r1.rank, r2.rank} == {1, 2}
