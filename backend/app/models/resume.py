import re
from typing import Literal

from pydantic import BaseModel, field_validator

_DATE_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


class EmploymentEntry(BaseModel):
    title: str
    company: str
    start_date: str  # YYYY-MM
    end_date: str | None  # YYYY-MM or null when is_current=True
    is_current: bool = False
    role_type: Literal["permanent", "contract", "internship"] = "permanent"

    @field_validator("start_date")
    @classmethod
    def _validate_start(cls, v: str) -> str:
        if not _DATE_RE.match(v):
            raise ValueError(f"start_date must be YYYY-MM, got {v!r}")
        return v

    @field_validator("end_date")
    @classmethod
    def _validate_end(cls, v: str | None) -> str | None:
        if v is not None and not _DATE_RE.match(v):
            raise ValueError(f"end_date must be YYYY-MM or null, got {v!r}")
        return v


class ResumeAnalysis(BaseModel):
    skills: list[str]
    certifications: list[str]
    employment_history: list[EmploymentEntry]
    extraction_confidence: Literal["high", "medium", "low"]
    low_confidence_reasons: list[str]


class MaskingResult(BaseModel):
    masked_text: str
    # Maps category → list of matched strings (audit log only, never used for scoring)
    stripped_categories: dict[str, list[str]]


class TenureResult(BaseModel):
    avg_tenure_months: float | None
    avg_tenure_years: float | None
    is_frequent_switcher: bool
    insufficient_history: bool
    flag_message: str | None
    qualifying_role_titles: list[str]  # permanent completed roles used in calc
    excluded_role_titles: list[str]    # contract/internship roles excluded


class ExperienceResult(BaseModel):
    total_months: int
    total_years: float
    tenure: TenureResult
