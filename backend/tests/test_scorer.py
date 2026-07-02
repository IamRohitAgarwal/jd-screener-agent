"""Scoring engine tests.

Pure-function sub-scorers are tested directly.
score_candidate patches _score_certifications (the only LLM-dependent sub-scorer).
The consistency check runs score_candidate twice and asserts identical output.
"""

from unittest.mock import AsyncMock, patch

import pytest

from app.models.embedding import SkillMatchDetail, SkillMatchResult
from app.models.jd import CategoryWeights, JDAnalysis, SkillEntry
from app.models.resume import (
    ExperienceResult,
    ResumeAnalysis,
    TenureResult,
)
from app.models.score import CandidateScore, CriterionBreakdown, ScoringInput
from app.services.scorer import (
    _score_experience,
    _score_job_stability,
    _score_skills,
    _verdict,
    build_shortlist,
    score_candidate,
)


# ---------------------------------------------------------------------------
# Fixtures / factories
# ---------------------------------------------------------------------------

def _jd() -> JDAnalysis:
    """JD with two primary skills, one secondary, one cert, 5-year requirement.

    Category weights 30/20/10/20/10/10 → normalised to 0.3/0.2/0.1/0.2/0.1/0.1.
    Primary skill weights 3/2 → normalised to 0.6/0.4.
    """
    return JDAnalysis(
        primary_skills=[
            SkillEntry(skill="Python", weight=3),
            SkillEntry(skill="FastAPI", weight=2),
        ],
        secondary_skills=[SkillEntry(skill="Docker", weight=1)],
        certifications=["AWS Developer"],
        required_experience_years=5.0,
        role_domain_context="Backend Python development",
        category_weights=CategoryWeights(
            primary_skills=30,
            secondary_skills=20,
            certifications=10,
            experience=20,
            job_stability=10,
            semantic_match=10,
        ),
    )


def _resume() -> ResumeAnalysis:
    return ResumeAnalysis(
        skills=["Python", "Docker"],
        certifications=["AWS Developer"],
        employment_history=[],
        extraction_confidence="high",
        low_confidence_reasons=[],
    )


def _tenure(avg_months: float | None = 24.0, insufficient: bool = False) -> TenureResult:
    if insufficient:
        return TenureResult(
            avg_tenure_months=None,
            avg_tenure_years=None,
            is_frequent_switcher=False,
            insufficient_history=True,
            flag_message="Fewer than 2 permanent completed roles.",
            qualifying_role_titles=[],
            excluded_role_titles=[],
        )
    return TenureResult(
        avg_tenure_months=avg_months,
        avg_tenure_years=(avg_months or 0) / 12,
        is_frequent_switcher=(avg_months or 0) < 18.0,
        insufficient_history=False,
        flag_message=(
            f"Frequent job switcher: avg tenure {(avg_months or 0)/12:.1f} yrs."
            if (avg_months or 0) < 18.0
            else None
        ),
        qualifying_role_titles=["Senior Dev", "Dev"],
        excluded_role_titles=[],
    )


def _experience(total_years: float = 5.0, avg_months: float | None = 24.0) -> ExperienceResult:
    return ExperienceResult(
        total_months=int(total_years * 12),
        total_years=total_years,
        tenure=_tenure(avg_months),
    )


def _primary_match(matched_skills: list[str], jd: JDAnalysis) -> SkillMatchResult:
    """Build a SkillMatchResult where exactly the listed JD skill names are matched."""
    matched = [
        SkillMatchDetail(
            jd_skill=s,
            resume_skill=s,
            similarity=0.99,
            matched=True,
        )
        for s in matched_skills
    ]
    all_jd = [e.skill for e in jd.primary_skills]
    unmatched = [s for s in all_jd if s not in matched_skills]
    details = matched + [
        SkillMatchDetail(jd_skill=s, resume_skill=None, similarity=None, matched=False)
        for s in unmatched
    ]
    return SkillMatchResult(matched=matched, unmatched_jd_skills=unmatched, match_details=details)


def _secondary_match_all(jd: JDAnalysis) -> SkillMatchResult:
    matched = [
        SkillMatchDetail(jd_skill=e.skill, resume_skill=e.skill, similarity=0.99, matched=True)
        for e in jd.secondary_skills
    ]
    return SkillMatchResult(matched=matched, unmatched_jd_skills=[], match_details=matched)


def _scoring_input(
    jd: JDAnalysis | None = None,
    resume: ResumeAnalysis | None = None,
    exp: ExperienceResult | None = None,
    primary: SkillMatchResult | None = None,
    secondary: SkillMatchResult | None = None,
    semantic_sim: float = 0.7,
    candidate_id: str = "alice.pdf",
) -> ScoringInput:
    jd = jd or _jd()
    return ScoringInput(
        candidate_id=candidate_id,
        jd_analysis=jd,
        resume_analysis=resume or _resume(),
        experience_result=exp or _experience(total_years=3.0),
        primary_match=primary or _primary_match(["Python"], jd),
        secondary_match=secondary or _secondary_match_all(jd),
        semantic_sim=semantic_sim,
    )


# ---------------------------------------------------------------------------
# _verdict
# ---------------------------------------------------------------------------

class TestVerdict:
    def test_exactly_75_is_strong(self):
        assert _verdict(75.0) == "Strong"

    def test_above_75_is_strong(self):
        assert _verdict(90.0) == "Strong"

    def test_just_below_75_is_moderate(self):
        assert _verdict(74.99) == "Moderate"

    def test_exactly_50_is_moderate(self):
        assert _verdict(50.0) == "Moderate"

    def test_just_below_50_is_weak(self):
        assert _verdict(49.99) == "Weak"

    def test_zero_is_weak(self):
        assert _verdict(0.0) == "Weak"


# ---------------------------------------------------------------------------
# _score_skills
# ---------------------------------------------------------------------------

class TestScoreSkills:
    def test_all_matched_returns_100(self):
        jd = _jd()
        match = _primary_match(["Python", "FastAPI"], jd)
        sub, ev, fl = _score_skills(jd.primary_skills, match)
        assert sub == 100.0
        assert fl == []

    def test_partial_match_returns_proportional_score(self):
        """Only Python matched (weight 0.6 after normalisation) → sub=60."""
        jd = _jd()
        match = _primary_match(["Python"], jd)
        sub, ev, fl = _score_skills(jd.primary_skills, match)
        assert sub == pytest.approx(60.0, abs=0.01)
        assert any("Python" in e for e in ev)
        assert any("FastAPI" in f for f in fl)

    def test_no_match_returns_zero_with_flags(self):
        jd = _jd()
        match = _primary_match([], jd)
        sub, ev, fl = _score_skills(jd.primary_skills, match)
        assert sub == 0.0
        assert len(fl) == 2  # Python and FastAPI both flagged

    def test_llm_confirmed_match_noted_in_evidence(self):
        jd = _jd()
        matched = [
            SkillMatchDetail(
                jd_skill="Python",
                resume_skill="Python developer",
                similarity=0.70,
                matched=True,
                confirmed_by_llm=True,
            )
        ]
        match = SkillMatchResult(
            matched=matched,
            unmatched_jd_skills=["FastAPI"],
            match_details=matched + [
                SkillMatchDetail(jd_skill="FastAPI", resume_skill=None, similarity=None, matched=False)
            ],
        )
        _, ev, _ = _score_skills(jd.primary_skills, match)
        assert any("[LLM-confirmed]" in e for e in ev)

    def test_alias_noted_in_evidence(self):
        """When resume_skill differs from jd_skill, the alias appears in evidence."""
        jd = _jd()
        matched = [
            SkillMatchDetail(
                jd_skill="Python",
                resume_skill="Python 3",
                similarity=0.92,
                matched=True,
            )
        ]
        match = SkillMatchResult(
            matched=matched,
            unmatched_jd_skills=["FastAPI"],
            match_details=matched + [
                SkillMatchDetail(jd_skill="FastAPI", resume_skill=None, similarity=None, matched=False)
            ],
        )
        _, ev, _ = _score_skills(jd.primary_skills, match)
        assert any("Python 3" in e for e in ev)

    def test_empty_jd_skills_returns_zero_evidence_flags(self):
        match = SkillMatchResult(matched=[], unmatched_jd_skills=[], match_details=[])
        sub, ev, fl = _score_skills([], match)
        assert sub == 0.0
        assert ev == []
        assert fl == []


# ---------------------------------------------------------------------------
# _score_experience
# ---------------------------------------------------------------------------

class TestScoreExperience:
    def test_meets_requirement_exactly_returns_100(self):
        sub, _, fl = _score_experience(5.0, 5.0)
        assert sub == 100.0
        assert fl == []

    def test_exceeds_requirement_capped_at_100(self):
        sub, _, _ = _score_experience(10.0, 5.0)
        assert sub == 100.0

    def test_under_requirement_proportional(self):
        sub, _, fl = _score_experience(3.0, 5.0)
        assert sub == pytest.approx(60.0, abs=0.01)
        assert any("gap" in f.lower() for f in fl)

    def test_zero_experience_vs_requirement_returns_0(self):
        sub, _, fl = _score_experience(0.0, 5.0)
        assert sub == 0.0
        assert fl  # gap flag present

    def test_no_requirement_scores_against_baseline(self):
        """7 years vs baseline of 7 → 100."""
        sub, ev, _ = _score_experience(7.0, None)
        assert sub == 100.0
        assert any("baseline" in e.lower() for e in ev)

    def test_no_requirement_partial_score(self):
        """3.5 years vs 7-year baseline → 50."""
        sub, _, _ = _score_experience(3.5, None)
        assert sub == pytest.approx(50.0, abs=0.01)

    def test_zero_required_years_returns_100(self):
        sub, _, _ = _score_experience(0.0, 0.0)
        assert sub == 100.0

    def test_gap_flag_shows_shortfall(self):
        _, _, fl = _score_experience(2.0, 5.0)
        assert any("3.0 yrs short" in f for f in fl)


# ---------------------------------------------------------------------------
# _score_job_stability
# ---------------------------------------------------------------------------

class TestScoreJobStability:
    def test_tenure_above_threshold_returns_100(self):
        sub, ev, fl = _score_job_stability(_tenure(avg_months=24.0))
        assert sub == 100.0
        assert fl == []
        assert any("2.0 yrs" in e for e in ev)

    def test_tenure_at_threshold_returns_100(self):
        sub, _, _ = _score_job_stability(_tenure(avg_months=18.0))
        assert sub == 100.0

    def test_tenure_below_threshold_proportional(self):
        sub, _, fl = _score_job_stability(_tenure(avg_months=9.0))
        assert sub == pytest.approx(50.0, abs=0.01)
        assert fl  # frequent switcher flag

    def test_zero_tenure_returns_zero(self):
        sub, _, fl = _score_job_stability(_tenure(avg_months=0.0))
        assert sub == 0.0
        assert fl

    def test_insufficient_history_returns_100_no_penalty(self):
        sub, ev, fl = _score_job_stability(_tenure(insufficient=True))
        assert sub == 100.0
        assert fl == []
        assert ev  # note shown

    def test_frequent_switcher_flag_always_present(self):
        """Flag appears even on candidates who would otherwise score well elsewhere."""
        _, _, fl = _score_job_stability(_tenure(avg_months=12.0))
        assert fl  # flag must always appear

    def test_excluded_roles_noted_in_evidence(self):
        tenure = TenureResult(
            avg_tenure_months=24.0,
            avg_tenure_years=2.0,
            is_frequent_switcher=False,
            insufficient_history=False,
            flag_message=None,
            qualifying_role_titles=["Senior Dev"],
            excluded_role_titles=["Intern at Google"],
        )
        _, ev, _ = _score_job_stability(tenure)
        assert any("Intern at Google" in e for e in ev)


# ---------------------------------------------------------------------------
# score_candidate (async, cert scoring mocked)
# ---------------------------------------------------------------------------

class TestScoreCandidate:
    async def test_scoring_math_exact(self):
        """Verify final_score = Σ(sub_score_i × weight_i) for known inputs.

        Setup (after JDAnalysis weight normalisation):
          category weights: primary=0.3, secondary=0.2, certs=0.1, exp=0.2, stability=0.1, sem=0.1
          p_sub = 60  (Python matched, w=0.6; FastAPI missing)
          s_sub = 100 (Docker matched)
          c_sub = 80  (mocked cert score)
          e_sub = 60  (3 yrs vs 5 required)
          j_sub = 100 (avg tenure 24 months)
          sem_sub = 70 (semantic_sim=0.7)

          final = 60*0.3 + 100*0.2 + 80*0.1 + 60*0.2 + 100*0.1 + 70*0.1
                = 18 + 20 + 8 + 12 + 10 + 7 = 75.0
        """
        inp = _scoring_input(
            exp=_experience(total_years=3.0, avg_months=24.0),
            semantic_sim=0.7,
        )

        with patch(
            "app.services.scorer._score_certifications",
            new_callable=AsyncMock,
        ) as mock_cert:
            mock_cert.return_value = (80.0, ["✓ AWS Developer"], [])
            result = await score_candidate(inp)

        assert result.final_score == pytest.approx(75.0, abs=0.01)
        assert result.verdict == "Strong"
        assert result.candidate_id == "alice.pdf"

    async def test_verdict_weak_when_score_below_50(self):
        inp = _scoring_input(
            exp=_experience(total_years=0.5, avg_months=6.0),
            primary=_primary_match([], _jd()),
            semantic_sim=0.1,
        )
        with patch(
            "app.services.scorer._score_certifications",
            new_callable=AsyncMock,
        ) as mock_cert:
            mock_cert.return_value = (0.0, [], ["✗ Missing: AWS Developer"])
            result = await score_candidate(inp)

        assert result.verdict == "Weak"
        assert result.final_score < 50.0

    async def test_breakdown_has_six_criteria(self):
        inp = _scoring_input()
        with patch(
            "app.services.scorer._score_certifications",
            new_callable=AsyncMock,
            return_value=(100.0, ["✓ AWS Developer"], []),
        ):
            result = await score_candidate(inp)

        assert len(result.breakdown) == 6
        names = {b.name for b in result.breakdown}
        assert names == {
            "primary_skills", "secondary_skills", "certifications",
            "experience", "job_stability", "semantic_match",
        }

    async def test_weights_summary_sums_to_one(self):
        inp = _scoring_input()
        with patch(
            "app.services.scorer._score_certifications",
            new_callable=AsyncMock,
            return_value=(100.0, [], []),
        ):
            result = await score_candidate(inp)

        assert sum(result.weights_summary.values()) == pytest.approx(1.0, abs=1e-6)

    async def test_score_clamped_between_0_and_100(self):
        """Even extreme inputs stay in [0, 100]."""
        jd = _jd()
        inp = _scoring_input(
            primary=_primary_match(["Python", "FastAPI"], jd),
            secondary=_secondary_match_all(jd),
            exp=_experience(total_years=99.0, avg_months=600.0),
            semantic_sim=1.0,
        )
        with patch(
            "app.services.scorer._score_certifications",
            new_callable=AsyncMock,
            return_value=(100.0, [], []),
        ):
            result = await score_candidate(inp)

        assert 0.0 <= result.final_score <= 100.0


# ---------------------------------------------------------------------------
# build_shortlist
# ---------------------------------------------------------------------------

class TestBuildShortlist:
    def _make_score(
        self,
        candidate_id: str,
        final: float,
        primary_sub: float = 50.0,
        exp_sub: float = 50.0,
        verdict: str = "Moderate",
        flags: list[str] | None = None,
    ) -> CandidateScore:
        return CandidateScore(
            candidate_id=candidate_id,
            final_score=final,
            verdict=verdict,
            breakdown=[
                CriterionBreakdown(name="primary_skills", weight=0.3, sub_score=primary_sub, evidence=[], flags=flags or []),
                CriterionBreakdown(name="secondary_skills", weight=0.2, sub_score=50.0, evidence=[], flags=[]),
                CriterionBreakdown(name="certifications", weight=0.1, sub_score=50.0, evidence=[], flags=[]),
                CriterionBreakdown(name="experience", weight=0.2, sub_score=exp_sub, evidence=[], flags=[]),
                CriterionBreakdown(name="job_stability", weight=0.1, sub_score=50.0, evidence=[], flags=[]),
                CriterionBreakdown(name="semantic_match", weight=0.1, sub_score=50.0, evidence=[], flags=[]),
            ],
            weights_summary={},
        )

    def test_sorted_by_final_score_desc(self):
        scores = [
            self._make_score("B", 60.0),
            self._make_score("A", 80.0),
            self._make_score("C", 40.0),
        ]
        shortlist = build_shortlist(scores)
        assert [e.candidate_id for e in shortlist] == ["A", "B", "C"]

    def test_rank_assignment_starts_at_one(self):
        scores = [self._make_score("A", 70.0), self._make_score("B", 50.0)]
        shortlist = build_shortlist(scores)
        assert shortlist[0].rank == 1
        assert shortlist[1].rank == 2

    def test_tie_broken_by_primary_skills_sub_score(self):
        """Two candidates with equal final_score; higher primary-skills sub-score ranks first."""
        scores = [
            self._make_score("A", 70.0, primary_sub=40.0),
            self._make_score("B", 70.0, primary_sub=80.0),
        ]
        shortlist = build_shortlist(scores)
        assert shortlist[0].candidate_id == "B"
        assert shortlist[1].candidate_id == "A"

    def test_tie_broken_by_experience_when_primary_equal(self):
        scores = [
            self._make_score("A", 70.0, primary_sub=60.0, exp_sub=40.0),
            self._make_score("B", 70.0, primary_sub=60.0, exp_sub=80.0),
        ]
        shortlist = build_shortlist(scores)
        assert shortlist[0].candidate_id == "B"

    def test_flags_aggregated_from_all_criteria(self):
        score = self._make_score("A", 70.0, flags=["✗ Missing: Python", "✗ Missing: Docker"])
        shortlist = build_shortlist([score])
        assert "✗ Missing: Python" in shortlist[0].flags
        assert "✗ Missing: Docker" in shortlist[0].flags

    def test_empty_input_returns_empty_list(self):
        assert build_shortlist([]) == []

    def test_single_candidate_rank_is_one(self):
        shortlist = build_shortlist([self._make_score("A", 55.0)])
        assert shortlist[0].rank == 1


# ---------------------------------------------------------------------------
# Consistency check
# ---------------------------------------------------------------------------

class TestConsistency:
    async def test_score_same_input_twice_gives_identical_result(self):
        """With all LLM calls mocked, scoring must be fully deterministic."""
        inp = _scoring_input(semantic_sim=0.65)
        cert_return = (75.0, ["✓ AWS Developer"], [])

        with patch(
            "app.services.scorer._score_certifications",
            new_callable=AsyncMock,
            return_value=cert_return,
        ):
            result1 = await score_candidate(inp)

        with patch(
            "app.services.scorer._score_certifications",
            new_callable=AsyncMock,
            return_value=cert_return,
        ):
            result2 = await score_candidate(inp)

        assert result1.final_score == result2.final_score
        assert result1.verdict == result2.verdict
        assert len(result1.breakdown) == len(result2.breakdown)
        for b1, b2 in zip(result1.breakdown, result2.breakdown):
            assert b1.name == b2.name
            assert b1.sub_score == pytest.approx(b2.sub_score, abs=1e-9)
