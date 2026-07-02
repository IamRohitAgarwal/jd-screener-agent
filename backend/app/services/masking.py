"""Bias-masking service.

Strips identity signals from resume text before it reaches any LLM or
embedding call. This is a required v1 guardrail (spec §9.1).

The candidate name is masked separately via `mask_name()` after it has been
extracted from the raw text for use as an identifier.
"""

import logging
import re

from app.models.resume import MaskingResult

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Compiled patterns — each tuple is (category_label, compiled_pattern)
# Applied in order; earlier substitutions affect later pattern matches.
# ---------------------------------------------------------------------------

_PATTERNS: list[tuple[str, re.Pattern]] = [
    # Email
    (
        "email",
        re.compile(r"[\w.%+\-]+@[\w\-]+\.[\w.\-]{2,}", re.IGNORECASE),
    ),
    # Phone numbers — common US/international formats
    (
        "phone",
        re.compile(
            r"(\+?1[-.\s]?)?"           # optional country code
            r"\(?\d{3}\)?[-.\s]?"       # area code
            r"\d{3}[-.\s]?\d{4}"        # local number
            r"(?!\d)",                  # not followed by more digits
        ),
    ),
    # Date of birth / born
    (
        "dob_age",
        re.compile(
            r"\b(?:born|dob|date\s+of\s+birth)\s*:?\s*"
            r"(?:\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4}"
            r"|\w+\s+\d{1,2},?\s+\d{4})",
            re.IGNORECASE,
        ),
    ),
    # Standalone "Age: 29" field
    (
        "dob_age",
        re.compile(r"\bage\s*:?\s*\d{2}\b", re.IGNORECASE),
    ),
    # Graduation year patterns: "Class of 2015", "Graduated in 2015", "Graduation Year: 2015"
    (
        "graduation",
        re.compile(
            r"\b(?:class\s+of|graduated?\s+(?:in\s+)?|graduation\s+year\s*:?\s*)\s*\d{4}\b",
            re.IGNORECASE,
        ),
    ),
    # Gender pronouns in parenthetical notation: (he/him), (she/her), (they/them), etc.
    (
        "gender_markers",
        re.compile(
            r"\(?\b(?:he\s*/\s*him(?:\s*/\s*his)?|she\s*/\s*her(?:\s*/\s*hers)?"
            r"|they\s*/\s*them(?:\s*/\s*theirs)?)\b\)?",
            re.IGNORECASE,
        ),
    ),
    # Gender field: "Gender: Male / Female / ..."
    (
        "gender_markers",
        re.compile(r"\bgender\s*:?\s*\w+", re.IGNORECASE),
    ),
    # Street address: "123 Main Street", "456 Oak Ave"
    (
        "address",
        re.compile(
            r"\b\d+\s+[A-Za-z0-9\s]{2,40}"
            r"\b(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Drive|Dr"
            r"|Lane|Ln|Court|Ct|Place|Pl|Way|Circle|Cir)\b",
            re.IGNORECASE,
        ),
    ),
    # City, State ZIP (US)
    (
        "address",
        re.compile(r"[A-Za-z\s]{2,30},\s+[A-Z]{2}\s+\d{5}(?:-\d{4})?"),
    ),
    # Photo / image URL reference
    (
        "photo",
        re.compile(
            r"\bphoto\s*:?\s*(?:https?://\S+|\S+\.(?:jpg|jpeg|png|gif|bmp))\b",
            re.IGNORECASE,
        ),
    ),
]

_REDACTED = "[REDACTED]"
_NAME_PLACEHOLDER = "[NAME]"


def mask_pii(text: str, candidate_name: str | None = None) -> MaskingResult:
    """Replace PII patterns in resume text with redaction markers.

    Args:
        text: Raw (or pre-processed) resume text.
        candidate_name: If provided, occurrences of the full name are also masked.

    Returns:
        MaskingResult with the sanitized text and an audit log of what was found.
    """
    stripped: dict[str, list[str]] = {}

    # Mask the candidate's full name first (extracted separately on raw text)
    if candidate_name and candidate_name.strip():
        name = candidate_name.strip()
        if name in text:
            stripped.setdefault("name", []).append(name)
            text = text.replace(name, _NAME_PLACEHOLDER)

    for category, pattern in _PATTERNS:
        matches = [m.group(0) for m in pattern.finditer(text)]
        if matches:
            stripped.setdefault(category, []).extend(matches)
        text = pattern.sub(_REDACTED, text)

    if stripped:
        logger.info(
            "Bias masking removed PII categories: %s",
            sorted(stripped.keys()),
        )

    return MaskingResult(masked_text=text, stripped_categories=stripped)
