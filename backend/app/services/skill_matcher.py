"""Skill matching service.

Matches JD skills against resume skills using a two-stage pipeline:
1. Embedding cosine similarity — fast, runs locally
2. LLM confirmation — for borderline pairs (handles abbreviations like JS/JavaScript)

Thresholds from config:
  skill_match_threshold       (default 0.75) → auto-match, no LLM needed
  skill_match_llm_threshold   (default 0.65) → send to LLM for confirmation
  Below llm_threshold                        → no match
"""

import numpy as np

from app.core.config import settings
from app.models.embedding import SkillMatchDetail, SkillMatchResult
from app.services.embeddings import cosine_similarity_matrix, embed
from app.services.llm import call_with_tool

_LLM_CONFIRM_TOOL: dict = {
    "name": "submit_skill_confirmations",
    "description": (
        "Submit whether each skill pair from a job description and resume "
        "refers to the same or equivalent technology/skill."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "confirmations": {
                "type": "array",
                "description": "One boolean per pair, in the same order as submitted.",
                "items": {"type": "boolean"},
            }
        },
        "required": ["confirmations"],
    },
}


async def match_skills(
    jd_skills: list[str],
    resume_skills: list[str],
    auto_threshold: float | None = None,
    llm_threshold: float | None = None,
) -> SkillMatchResult:
    """Match JD skills to resume skills using embeddings + optional LLM confirmation.

    Args:
        jd_skills: Skills extracted from the job description.
        resume_skills: Skills extracted from the (bias-masked) resume.
        auto_threshold: Cosine similarity above which a match is accepted automatically.
        llm_threshold: Lower bound; pairs in [llm_threshold, auto_threshold) are
                       sent to the LLM for confirmation.

    Returns:
        SkillMatchResult with per-skill match details.
    """
    auto_t = auto_threshold if auto_threshold is not None else settings.skill_match_threshold
    llm_t = llm_threshold if llm_threshold is not None else settings.skill_match_llm_threshold

    if not jd_skills:
        return SkillMatchResult(matched=[], unmatched_jd_skills=[], match_details=[])

    if not resume_skills:
        no_match = [
            SkillMatchDetail(jd_skill=s, resume_skill=None, similarity=None, matched=False)
            for s in jd_skills
        ]
        return SkillMatchResult(
            matched=[],
            unmatched_jd_skills=jd_skills,
            match_details=no_match,
        )

    jd_vecs = await embed(jd_skills)
    res_vecs = await embed(resume_skills)
    sim_matrix = cosine_similarity_matrix(jd_vecs, res_vecs)

    details: list[SkillMatchDetail] = []
    # (position_in_details, resume_idx, similarity) for borderline pairs
    borderline: list[tuple[int, int, float]] = []

    for jd_idx in range(len(jd_skills)):
        best_res_idx = int(np.argmax(sim_matrix[jd_idx]))
        best_sim = float(sim_matrix[jd_idx][best_res_idx])

        if best_sim >= auto_t:
            details.append(
                SkillMatchDetail(
                    jd_skill=jd_skills[jd_idx],
                    resume_skill=resume_skills[best_res_idx],
                    similarity=round(best_sim, 4),
                    matched=True,
                )
            )
        elif best_sim >= llm_t:
            # Tentatively unmatched; will be updated after LLM pass
            borderline.append((len(details), best_res_idx, best_sim))
            details.append(
                SkillMatchDetail(
                    jd_skill=jd_skills[jd_idx],
                    resume_skill=resume_skills[best_res_idx],
                    similarity=round(best_sim, 4),
                    matched=False,
                )
            )
        else:
            details.append(
                SkillMatchDetail(
                    jd_skill=jd_skills[jd_idx],
                    resume_skill=resume_skills[best_res_idx] if best_sim > 0 else None,
                    similarity=round(best_sim, 4) if best_sim > 0 else None,
                    matched=False,
                )
            )

    # LLM confirmation pass for borderline pairs
    if borderline:
        pairs = [
            (jd_skills[jd_idx_of_detail(details, pos)], resume_skills[ri])
            for pos, ri, _ in borderline
        ]
        confirmed = await _llm_confirm(pairs)
        for i, (pos, _, _) in enumerate(borderline):
            details[pos].matched = confirmed[i]
            details[pos].confirmed_by_llm = True

    return SkillMatchResult(
        matched=[d for d in details if d.matched],
        unmatched_jd_skills=[d.jd_skill for d in details if not d.matched],
        match_details=details,
    )


def jd_idx_of_detail(details: list[SkillMatchDetail], pos: int) -> int:
    """Map a detail-list position back to the original jd_skills index.
    Since details are appended in jd_skills order, pos == jd_idx.
    """
    return pos


async def _llm_confirm(pairs: list[tuple[str, str]]) -> list[bool]:
    """Batch LLM confirmation for borderline (JD skill, resume skill) pairs."""
    pairs_text = "\n".join(
        f"{i + 1}. JD: '{jd}' | Resume: '{res}'"
        for i, (jd, res) in enumerate(pairs)
    )
    result = await call_with_tool(
        system=(
            "You are deciding whether pairs of skills from a job description and a resume "
            "refer to the same or equivalent technology. "
            "Common equivalences: JS = JavaScript, TS = TypeScript, "
            "K8s = Kubernetes, Postgres = PostgreSQL, Node = Node.js."
        ),
        messages=[
            {
                "role": "user",
                "content": (
                    "For each pair below, are the two skills equivalent?\n\n"
                    f"{pairs_text}\n\n"
                    "Submit one boolean per pair in the same order."
                ),
            }
        ],
        tool=_LLM_CONFIRM_TOOL,
    )
    confirmations: list[bool] = result.get("confirmations", [])
    # Pad in case LLM returned fewer results than expected
    while len(confirmations) < len(pairs):
        confirmations.append(False)
    return confirmations[: len(pairs)]
