"""Pipeline orchestrator — runs the full JD scoring pipeline for a single run.

Designed to be called as a FastAPI BackgroundTask. Creates its own DB session;
never uses the request-scoped session.

Status flow: pending → processing → completed | failed.
Per-resume errors are stored on the candidate row and never abort the batch.
Top-level errors (e.g. DB unreachable) are logged and swallowed so the
caller's event loop is not disrupted.
"""

import asyncio
import logging
import uuid
from dataclasses import dataclass

from sqlalchemy import select

from app.db.models import Candidate, Run
from app.models.jd import JDAnalysis
from app.models.score import CandidateScore, ScoringInput
from app.services.embeddings import semantic_score
from app.services.experience import compute_experience
from app.services.jd_analyzer import analyze_jd
from app.services.masking import mask_pii
from app.services.parser import parse_file
from app.services.resume_analyzer import analyze_resume, extract_candidate_name
from app.services.scorer import build_shortlist, score_candidate
from app.services.skill_matcher import match_skills

logger = logging.getLogger(__name__)


@dataclass
class _ResumeResult:
    name: str
    score: CandidateScore
    low_confidence: bool


async def _read_bytes(path: str) -> bytes:
    def _sync() -> bytes:
        with open(path, "rb") as f:
            return f.read()
    return await asyncio.to_thread(_sync)


async def _process_resume(
    candidate: Candidate,
    jd_analysis: JDAnalysis,
    jd_text: str,
) -> _ResumeResult:
    """Run the full per-resume pipeline: parse → mask → analyze → score."""
    raw = await _read_bytes(candidate.file_path)
    parsed = parse_file(raw, candidate.filename)

    # Name extraction on raw text; masking applied after
    name = await extract_candidate_name(parsed.text) or candidate.filename
    masking = mask_pii(parsed.text, name)
    resume = await analyze_resume(masking.masked_text)
    experience = compute_experience(resume.employment_history)

    jd_primary = [e.skill for e in jd_analysis.primary_skills]
    jd_secondary = [e.skill for e in jd_analysis.secondary_skills]

    # Primary and secondary skill matching run concurrently
    primary_match, secondary_match = await asyncio.gather(
        match_skills(jd_primary, resume.skills),
        match_skills(jd_secondary, resume.skills),
    )

    sem_sim = await semantic_score(jd_text, masking.masked_text)

    inp = ScoringInput(
        candidate_id=str(candidate.id),
        jd_analysis=jd_analysis,
        resume_analysis=resume,
        experience_result=experience,
        primary_match=primary_match,
        secondary_match=secondary_match,
        semantic_sim=sem_sim,
    )
    score = await score_candidate(inp)
    low_confidence = resume.extraction_confidence != "high"

    return _ResumeResult(name=name, score=score, low_confidence=low_confidence)


async def run_pipeline(
    run_id: uuid.UUID,
    session_factory=None,
) -> None:
    """Execute the full scoring pipeline for a run."""
    if session_factory is None:
        from app.db.session import AsyncSessionLocal
        session_factory = AsyncSessionLocal

    _log = {"run_id": str(run_id)}
    logger.info("Pipeline starting", extra=_log)

    try:
        async with session_factory() as db:
            run: Run | None = await db.get(Run, run_id)
            if run is None:
                logger.error("Run not found", extra=_log)
                return

            run.status = "processing"
            await db.commit()

            result = await db.execute(
                select(Candidate).where(Candidate.run_id == run_id)
            )
            candidates = list(result.scalars().all())
            logger.info("Candidates to process", extra={**_log, "count": len(candidates)})

            # JD analysis failure aborts the entire run
            try:
                jd_analysis = await analyze_jd(run.jd_text)
                logger.info("JD analysis complete", extra=_log)
            except Exception as exc:
                run.status = "failed"
                run.error_message = f"JD analysis failed: {exc}"
                await db.commit()
                logger.error("JD analysis failed", extra={**_log, "error": str(exc)})
                return

            # Per-resume processing — errors per candidate, batch continues
            resume_results: list[tuple[Candidate, _ResumeResult]] = []
            for candidate in candidates:
                _clog = {**_log, "candidate": candidate.filename}
                if candidate.parse_error or not candidate.file_path:
                    logger.info("Skipping candidate (parse error or no file)", extra=_clog)
                    continue
                try:
                    res = await _process_resume(candidate, jd_analysis, run.jd_text)
                    resume_results.append((candidate, res))
                    logger.info(
                        "Candidate scored",
                        extra={**_clog, "score": res.score.final_score, "verdict": res.score.verdict},
                    )
                except Exception as exc:
                    candidate.parse_error = f"Scoring error: {exc}"
                    logger.warning(
                        "Scoring error for candidate",
                        extra={**_clog, "error": str(exc)},
                        exc_info=True,
                    )

            # Build shortlist and persist results
            if resume_results:
                scores = [res.score for _, res in resume_results]
                shortlist = build_shortlist(scores)
                rank_map = {e.candidate_id: e.rank for e in shortlist}

                for candidate, res in resume_results:
                    candidate.name = res.name
                    candidate.final_score = res.score.final_score
                    candidate.verdict = res.score.verdict
                    candidate.breakdown_json = res.score.model_dump()
                    candidate.rank = rank_map.get(str(candidate.id))
                    candidate.low_confidence = res.low_confidence

            run.status = "completed"
            run.weights_json = jd_analysis.category_weights.model_dump()
            await db.commit()

            logger.info(
                "Pipeline completed",
                extra={**_log, "candidates_scored": len(resume_results)},
            )

    except Exception as exc:
        logger.error(
            "Unhandled pipeline error",
            extra={**_log, "error": str(exc)},
            exc_info=True,
        )
