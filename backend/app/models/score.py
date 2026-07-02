from pydantic import BaseModel

from app.models.embedding import SkillMatchResult
from app.models.jd import JDAnalysis
from app.models.resume import ExperienceResult, ResumeAnalysis


class CriterionBreakdown(BaseModel):
    name: str
    weight: float       # category weight applied (0-1)
    sub_score: float    # 0-100
    evidence: list[str] # matched items, notes
    flags: list[str]    # warnings / missing items


class CandidateScore(BaseModel):
    candidate_id: str
    final_score: float  # 0-100
    verdict: str        # "Strong" | "Moderate" | "Weak"
    breakdown: list[CriterionBreakdown]
    weights_summary: dict[str, float]

    def sub_score_for(self, criterion: str) -> float:
        for b in self.breakdown:
            if b.name == criterion:
                return b.sub_score
        return 0.0


class ShortlistEntry(BaseModel):
    rank: int
    candidate_id: str
    final_score: float
    verdict: str
    flags: list[str]  # all flags across all criteria, for quick scan


class ScoringResult(BaseModel):
    scores: list[CandidateScore]
    shortlist: list[ShortlistEntry]


class ScoringInput(BaseModel):
    candidate_id: str
    jd_analysis: JDAnalysis
    resume_analysis: ResumeAnalysis
    experience_result: ExperienceResult
    primary_match: SkillMatchResult
    secondary_match: SkillMatchResult
    semantic_sim: float  # 0.0 – 1.0
