import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, model_validator


class CandidateResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    filename: str
    name: str | None
    final_score: float | None
    verdict: str | None
    breakdown_json: dict | None
    rank: int | None
    parse_error: str | None
    low_confidence: bool


class RunResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    status: str
    created_at: datetime
    # jd_file_path is NOT exposed — it leaks server filesystem paths.
    # jd_uploaded indicates whether the JD was supplied as an uploaded file.
    jd_uploaded: bool = False
    weights_json: dict | None
    error_message: str | None
    candidates: list[CandidateResponse]

    @model_validator(mode="before")
    @classmethod
    def _map_jd_file(cls, data: Any) -> Any:
        """Derive jd_uploaded from the ORM object's jd_file_path without exposing the path."""
        if hasattr(data, "jd_file_path"):
            return {
                "id": data.id,
                "status": data.status,
                "created_at": data.created_at,
                "jd_uploaded": data.jd_file_path is not None,
                "weights_json": data.weights_json,
                "error_message": data.error_message,
                "candidates": list(data.candidates),
            }
        return data


class RunSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    status: str
    created_at: datetime
    candidate_count: int = 0
