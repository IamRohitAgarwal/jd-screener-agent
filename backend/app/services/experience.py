"""Deterministic experience and tenure computation (spec §5.4, §5.5, §7).

Pure functions — no LLM, no I/O. Fully unit-testable.
"""

from datetime import date

from app.models.resume import EmploymentEntry, ExperienceResult, TenureResult

# Threshold from spec §7: avg tenure < 1.5 years → frequent switcher
_SWITCHER_THRESHOLD_MONTHS: float = 1.5 * 12  # 18.0
_MIN_COMPLETED_ROLES: int = 2


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _parse_ym(ym: str) -> date:
    """Parse a YYYY-MM string to the first day of that month."""
    year, month = ym.split("-")
    return date(int(year), int(month), 1)


def _months_between(start: date, end: date) -> int:
    """Whole months from start (inclusive) to end.  Always >= 0."""
    return max(0, (end.year - start.year) * 12 + (end.month - start.month))


def _merge_intervals(intervals: list[tuple[date, date]]) -> list[tuple[date, date]]:
    """Merge overlapping [start, end] date intervals.

    Prevents double-counting when roles overlap (e.g. consulting + full-time).
    """
    if not intervals:
        return []
    sorted_iv = sorted(intervals, key=lambda x: x[0])
    merged: list[list[date]] = [list(sorted_iv[0])]
    for start, end in sorted_iv[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(s, e) for s, e in merged]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_experience(
    roles: list[EmploymentEntry],
    today: date | None = None,
) -> ExperienceResult:
    """Compute total experience and tenure metrics for a list of roles.

    Args:
        roles: Employment history from the resume analysis.
        today: Override "today" for testing (default: date.today()).

    Returns:
        ExperienceResult with total months, average tenure, and switcher flag.
    """
    today = today or date.today()

    # -----------------------------------------------------------------------
    # 1. Total experience — merge overlapping intervals across ALL roles
    # -----------------------------------------------------------------------
    intervals: list[tuple[date, date]] = []
    for role in roles:
        start = _parse_ym(role.start_date)
        if role.is_current or role.end_date is None:
            end = today
        else:
            end = _parse_ym(role.end_date)
        if end >= start:
            intervals.append((start, end))

    merged = _merge_intervals(intervals)
    total_months = sum(_months_between(s, e) for s, e in merged)

    # -----------------------------------------------------------------------
    # 2. Tenure — permanent, completed (non-current, has end_date) roles only
    # -----------------------------------------------------------------------
    qualifying = [
        r for r in roles
        if r.role_type == "permanent"
        and not r.is_current
        and r.end_date is not None
    ]
    excluded = [
        r for r in roles
        if r.role_type in ("contract", "internship")
    ]

    insufficient = len(qualifying) < _MIN_COMPLETED_ROLES
    avg_months: float | None = None
    avg_years: float | None = None
    is_switcher = False
    flag: str | None = None

    if insufficient:
        flag = (
            f"Insufficient history: {len(qualifying)} completed permanent role(s) found "
            f"(minimum {_MIN_COMPLETED_ROLES} required for tenure calculation)."
        )
    else:
        tenures = [
            _months_between(_parse_ym(r.start_date), _parse_ym(r.end_date))
            for r in qualifying
        ]
        avg_months = sum(tenures) / len(tenures)
        avg_years = round(avg_months / 12, 2)

        if avg_months < _SWITCHER_THRESHOLD_MONTHS:
            is_switcher = True
            flag = (
                f"Frequent job switcher: avg tenure {avg_years:.1f} yrs "
                f"({avg_months:.1f} months) across {len(qualifying)} completed "
                f"permanent role(s). Threshold: 1.5 yrs."
            )

    return ExperienceResult(
        total_months=total_months,
        total_years=round(total_months / 12, 2),
        tenure=TenureResult(
            avg_tenure_months=avg_months,
            avg_tenure_years=avg_years,
            is_frequent_switcher=is_switcher,
            insufficient_history=insufficient,
            flag_message=flag,
            qualifying_role_titles=[r.title for r in qualifying],
            excluded_role_titles=[r.title for r in excluded],
        ),
    )
