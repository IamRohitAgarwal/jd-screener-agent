"""Scoring engine — computes six sub-scores and combines them into a final weighted score."""

from app.models.embedding import SkillMatchResult
from app.models.jd import SkillEntry
from app.models.resume import TenureResult
from app.models.score import CandidateScore, CriterionBreakdown, ShortlistEntry, ScoringInput
from app.services.llm import call_with_tool

_STABILITY_THRESHOLD_MONTHS = 18.0  # 1.5 years
_EXPERIENCE_BASELINE_YEARS = 7.0    # used when JD specifies no requirement

_CERT_TOOL: dict = {
    "name": "submit_cert_scores",
    "description": "Score how well the candidate's certifications match JD requirements.",
    "input_schema": {
        "type": "object",
        "properties": {
            "cert_scores": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "required_cert": {"type": "string"},
                        "matched_cert": {
                            "description": "Candidate cert that matches, or null if none.",
                            "oneOf": [{"type": "string"}, {"type": "null"}],
                        },
                        "credit": {
                            "type": "number",
                            "minimum": 0,
                            "maximum": 1,
                            "description": "1.0=exact/equivalent, 0.5=related/partial, 0.0=missing",
                        },
                        "note": {
                            "type": "string",
                            "description": "Explanation, especially for partial credit.",
                        },
                    },
                    "required": ["required_cert", "matched_cert", "credit", "note"],
                },
            }
        },
        "required": ["cert_scores"],
    },
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _clamp(v: float) -> float:
    return round(max(0.0, min(100.0, v)), 2)


def _verdict(score: float) -> str:
    if score >= 75.0:
        return "Strong"
    if score >= 50.0:
        return "Moderate"
    return "Weak"


# ---------------------------------------------------------------------------
# Sub-score functions (pure, except certifications)
# ---------------------------------------------------------------------------

def _score_skills(
    jd_skills: list[SkillEntry],
    match_result: SkillMatchResult,
) -> tuple[float, list[str], list[str]]:
    """Weighted sum of matched JD skills. Skill weights already sum to 1.0."""
    matched_map = {d.jd_skill: d for d in match_result.matched}
    evidence: list[str] = []
    flags: list[str] = []
    weighted_sum = 0.0

    for entry in jd_skills:
        if entry.skill in matched_map:
            weighted_sum += entry.weight
            detail = matched_map[entry.skill]
            note = f"✓ {entry.skill}"
            if detail.resume_skill and detail.resume_skill.lower() != entry.skill.lower():
                note += f" (as '{detail.resume_skill}')"
            if detail.confirmed_by_llm:
                note += " [LLM-confirmed]"
            evidence.append(note)
        else:
            flags.append(f"✗ Missing: {entry.skill}")

    return _clamp(weighted_sum * 100), evidence, flags


def _score_experience(
    candidate_years: float,
    required_years: float | None,
) -> tuple[float, list[str], list[str]]:
    evidence = [f"Candidate experience: {candidate_years:.1f} yrs"]
    flags: list[str] = []

    if required_years is None:
        sub = _clamp((candidate_years / _EXPERIENCE_BASELINE_YEARS) * 100)
        evidence.append(
            f"No explicit requirement in JD — scored against {_EXPERIENCE_BASELINE_YEARS:.0f}-year baseline."
        )
    else:
        evidence.append(f"Required: {required_years:.1f} yrs")
        if required_years <= 0:
            sub = 100.0
        else:
            sub = _clamp((candidate_years / required_years) * 100)
        if candidate_years < required_years:
            gap = required_years - candidate_years
            flags.append(
                f"Experience gap: {candidate_years:.1f} yrs vs required {required_years:.1f} yrs "
                f"({gap:.1f} yrs short)."
            )

    return sub, evidence, flags


def _score_job_stability(tenure: TenureResult) -> tuple[float, list[str], list[str]]:
    evidence: list[str] = []
    flags: list[str] = []

    if tenure.insufficient_history:
        evidence.append(tenure.flag_message or "Insufficient role history for tenure calculation.")
        return 100.0, evidence, flags

    avg_m = tenure.avg_tenure_months or 0.0
    sub = _clamp((avg_m / _STABILITY_THRESHOLD_MONTHS) * 100)

    # Tenure info always shown per spec
    evidence.append(
        f"Avg tenure: {(tenure.avg_tenure_years or 0.0):.1f} yrs "
        f"({len(tenure.qualifying_role_titles)} completed permanent role(s))."
    )
    if tenure.is_frequent_switcher:
        flags.append(tenure.flag_message or "Frequent job switcher.")
    if tenure.excluded_role_titles:
        evidence.append(
            f"Excluded from tenure calc (contract/internship): "
            f"{', '.join(tenure.excluded_role_titles)}."
        )

    return sub, evidence, flags


async def _score_certifications(
    required: list[str],
    candidate: list[str],
) -> tuple[float, list[str], list[str]]:
    if not required:
        return 100.0, ["No certifications required by this JD."], []

    if not candidate:
        return 0.0, [], [f"Missing required cert: {c}" for c in required]

    result = await call_with_tool(
        system=(
            "You are evaluating how well a candidate's certifications match job description "
            "requirements. Allow partial credit for related or equivalent certifications."
        ),
        messages=[{
            "role": "user",
            "content": (
                f"JD requires: {required}\n"
                f"Candidate holds: {candidate}\n\n"
                "Score each required cert: 1.0=exact/equivalent, 0.5=related/partial, 0.0=missing."
            ),
        }],
        tool=_CERT_TOOL,
    )

    cert_scores = result.get("cert_scores", [])
    if not cert_scores:
        return 0.0, [], ["Certification matching failed — treating as unmatched."]

    total = sum(float(cs.get("credit", 0)) for cs in cert_scores)
    sub = _clamp((total / len(required)) * 100)
    evidence: list[str] = []
    flags: list[str] = []

    for cs in cert_scores:
        credit = float(cs.get("credit", 0))
        req = cs.get("required_cert", "")
        note = cs.get("note", "")
        if credit >= 1.0:
            evidence.append(f"✓ {req}")
        elif credit > 0:
            evidence.append(f"~ {req} — partial credit ({note})")
        else:
            flags.append(f"✗ Missing required cert: {req}")

    return sub, evidence, flags


# ---------------------------------------------------------------------------
# Main scoring function
# ---------------------------------------------------------------------------

async def score_candidate(inp: ScoringInput) -> CandidateScore:
    """Compute a full weighted score for one candidate against the JD."""
    cw = inp.jd_analysis.category_weights

    p_sub, p_ev, p_fl = _score_skills(inp.jd_analysis.primary_skills, inp.primary_match)
    s_sub, s_ev, s_fl = _score_skills(inp.jd_analysis.secondary_skills, inp.secondary_match)
    c_sub, c_ev, c_fl = await _score_certifications(
        inp.jd_analysis.certifications,
        inp.resume_analysis.certifications,
    )
    e_sub, e_ev, e_fl = _score_experience(
        inp.experience_result.total_years,
        inp.jd_analysis.required_experience_years,
    )
    j_sub, j_ev, j_fl = _score_job_stability(inp.experience_result.tenure)
    sem_sub = _clamp(inp.semantic_sim * 100)

    final = _clamp(
        p_sub * cw.primary_skills
        + s_sub * cw.secondary_skills
        + c_sub * cw.certifications
        + e_sub * cw.experience
        + j_sub * cw.job_stability
        + sem_sub * cw.semantic_match
    )

    breakdown = [
        CriterionBreakdown(name="primary_skills",   weight=cw.primary_skills,   sub_score=p_sub,   evidence=p_ev,   flags=p_fl),
        CriterionBreakdown(name="secondary_skills", weight=cw.secondary_skills, sub_score=s_sub,   evidence=s_ev,   flags=s_fl),
        CriterionBreakdown(name="certifications",   weight=cw.certifications,   sub_score=c_sub,   evidence=c_ev,   flags=c_fl),
        CriterionBreakdown(name="experience",       weight=cw.experience,       sub_score=e_sub,   evidence=e_ev,   flags=e_fl),
        CriterionBreakdown(name="job_stability",    weight=cw.job_stability,    sub_score=j_sub,   evidence=j_ev,   flags=j_fl),
        CriterionBreakdown(
            name="semantic_match",
            weight=cw.semantic_match,
            sub_score=sem_sub,
            evidence=[f"Semantic similarity: {inp.semantic_sim:.3f}"],
            flags=[],
        ),
    ]

    return CandidateScore(
        candidate_id=inp.candidate_id,
        final_score=final,
        verdict=_verdict(final),
        breakdown=breakdown,
        weights_summary={
            "primary_skills":   cw.primary_skills,
            "secondary_skills": cw.secondary_skills,
            "certifications":   cw.certifications,
            "experience":       cw.experience,
            "job_stability":    cw.job_stability,
            "semantic_match":   cw.semantic_match,
        },
    )


# ---------------------------------------------------------------------------
# Shortlist builder
# ---------------------------------------------------------------------------

def build_shortlist(scores: list[CandidateScore]) -> list[ShortlistEntry]:
    """Sort by final_score desc; tie-break: primary_skills sub-score, then experience sub-score."""
    def _key(cs: CandidateScore) -> tuple:
        return (
            -cs.final_score,
            -cs.sub_score_for("primary_skills"),
            -cs.sub_score_for("experience"),
        )

    ranked = sorted(scores, key=_key)
    return [
        ShortlistEntry(
            rank=i + 1,
            candidate_id=cs.candidate_id,
            final_score=cs.final_score,
            verdict=cs.verdict,
            flags=[f for b in cs.breakdown for f in b.flags],
        )
        for i, cs in enumerate(ranked)
    ]
