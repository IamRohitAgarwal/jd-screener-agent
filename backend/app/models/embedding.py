from pydantic import BaseModel


class SkillMatchDetail(BaseModel):
    jd_skill: str
    resume_skill: str | None  # None when no match found
    similarity: float | None  # None when below all thresholds
    matched: bool
    confirmed_by_llm: bool = False


class SkillMatchResult(BaseModel):
    matched: list[SkillMatchDetail]
    unmatched_jd_skills: list[str]
    match_details: list[SkillMatchDetail]  # full detail for every JD skill
