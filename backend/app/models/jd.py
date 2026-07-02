from pydantic import BaseModel, model_validator


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _normalize(values: list[float]) -> list[float]:
    """Divide each value by the sum so they sum to 1.0.
    Falls back to equal weights when all values are zero.
    """
    total = sum(values)
    if total == 0:
        n = len(values)
        return [1.0 / n] * n if n > 0 else []
    return [v / total for v in values]


# ---------------------------------------------------------------------------
# Sub-models
# ---------------------------------------------------------------------------

class SkillEntry(BaseModel):
    skill: str
    weight: float  # normalized to sum to 1.0 within its group


class CategoryWeights(BaseModel):
    primary_skills: float
    secondary_skills: float
    certifications: float
    experience: float
    job_stability: float
    semantic_match: float

    def as_list(self) -> list[float]:
        return [
            self.primary_skills,
            self.secondary_skills,
            self.certifications,
            self.experience,
            self.job_stability,
            self.semantic_match,
        ]


# ---------------------------------------------------------------------------
# Root model
# ---------------------------------------------------------------------------

class JDAnalysis(BaseModel):
    primary_skills: list[SkillEntry]
    secondary_skills: list[SkillEntry]
    certifications: list[str]
    required_experience_years: float | None
    role_domain_context: str
    category_weights: CategoryWeights

    @model_validator(mode="after")
    def _normalize_all_weights(self) -> "JDAnalysis":
        # Category weights → sum to 1.0
        raw = self.category_weights.as_list()
        n = _normalize(raw)
        self.category_weights = CategoryWeights(
            primary_skills=n[0],
            secondary_skills=n[1],
            certifications=n[2],
            experience=n[3],
            job_stability=n[4],
            semantic_match=n[5],
        )

        # Per-skill weights within each group → sum to 1.0
        self.primary_skills = _normalize_skill_list(self.primary_skills)
        self.secondary_skills = _normalize_skill_list(self.secondary_skills)

        return self


def _normalize_skill_list(skills: list[SkillEntry]) -> list[SkillEntry]:
    if not skills:
        return skills
    total = sum(s.weight for s in skills)
    if total == 0:
        eq = 1.0 / len(skills)
        return [SkillEntry(skill=s.skill, weight=eq) for s in skills]
    return [SkillEntry(skill=s.skill, weight=s.weight / total) for s in skills]
