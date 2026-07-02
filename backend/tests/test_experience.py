"""Deterministic unit tests for experience/tenure computation (spec §5.4, §5.5, §7).

All test cases use hand-labeled fixtures with known expected outcomes.
"""

from datetime import date

import pytest

from app.models.resume import EmploymentEntry
from app.services.experience import _merge_intervals, _months_between, compute_experience


# ---------------------------------------------------------------------------
# Helper to build EmploymentEntry quickly
# ---------------------------------------------------------------------------

def _role(
    title: str,
    start: str,
    end: str | None,
    is_current: bool = False,
    role_type: str = "permanent",
) -> EmploymentEntry:
    return EmploymentEntry(
        title=title,
        company="ACME",
        start_date=start,
        end_date=end,
        is_current=is_current,
        role_type=role_type,
    )


# ---------------------------------------------------------------------------
# Internal helper tests
# ---------------------------------------------------------------------------

class TestMonthsBetween:
    def test_same_month(self):
        d = date(2020, 6, 1)
        assert _months_between(d, d) == 0

    def test_one_month(self):
        assert _months_between(date(2020, 1, 1), date(2020, 2, 1)) == 1

    def test_one_year(self):
        assert _months_between(date(2020, 1, 1), date(2021, 1, 1)) == 12

    def test_cross_year(self):
        assert _months_between(date(2019, 11, 1), date(2021, 3, 1)) == 16

    def test_end_before_start_returns_zero(self):
        assert _months_between(date(2021, 1, 1), date(2020, 1, 1)) == 0


class TestMergeIntervals:
    def test_no_overlap(self):
        iv = [
            (date(2018, 1, 1), date(2019, 1, 1)),
            (date(2019, 6, 1), date(2020, 6, 1)),
        ]
        merged = _merge_intervals(iv)
        assert len(merged) == 2

    def test_exact_overlap(self):
        iv = [
            (date(2018, 1, 1), date(2020, 1, 1)),
            (date(2018, 6, 1), date(2019, 6, 1)),
        ]
        merged = _merge_intervals(iv)
        assert len(merged) == 1
        assert merged[0] == (date(2018, 1, 1), date(2020, 1, 1))

    def test_adjacent_intervals_not_merged(self):
        iv = [
            (date(2018, 1, 1), date(2019, 1, 1)),
            (date(2019, 1, 1), date(2020, 1, 1)),
        ]
        merged = _merge_intervals(iv)
        # Touching intervals are considered overlapping (start <= end)
        assert len(merged) == 1

    def test_empty_list(self):
        assert _merge_intervals([]) == []


# ---------------------------------------------------------------------------
# Total experience — known dates
# ---------------------------------------------------------------------------

class TestTotalExperience:
    def test_single_completed_role(self):
        roles = [_role("Dev", "2020-01", "2022-01")]
        result = compute_experience(roles)
        assert result.total_months == 24
        assert result.total_years == 2.0

    def test_two_non_overlapping_roles(self):
        roles = [
            _role("Dev", "2018-01", "2020-01"),  # 24 months
            _role("Lead", "2020-06", "2022-06"), # 24 months
        ]
        result = compute_experience(roles)
        assert result.total_months == 48

    def test_overlapping_roles_not_double_counted(self):
        """Consulting role overlaps with full-time role; total must not double-count."""
        roles = [
            _role("FTE", "2019-01", "2021-01"),        # 24 months
            _role("Consultant", "2019-07", "2020-07"),  # fully contained in FTE
        ]
        result = compute_experience(roles)
        assert result.total_months == 24  # not 36

    def test_partial_overlap_merged_correctly(self):
        roles = [
            _role("Role A", "2019-01", "2020-06"),  # 17 months
            _role("Role B", "2020-03", "2021-03"),  # 12 months, overlaps by 3
        ]
        # Merged: 2019-01 → 2021-03 = 26 months
        result = compute_experience(roles)
        assert result.total_months == 26

    def test_ongoing_role_uses_today(self):
        today = date(2024, 6, 1)
        roles = [_role("Current Job", "2022-06", None, is_current=True)]
        result = compute_experience(roles, today=today)
        assert result.total_months == 24  # 2022-06 → 2024-06

    def test_no_roles_returns_zero(self):
        result = compute_experience([])
        assert result.total_months == 0
        assert result.total_years == 0.0


# ---------------------------------------------------------------------------
# Tenure / frequent-switcher rule
# ---------------------------------------------------------------------------

class TestTenure:
    def test_stable_candidate_not_flagged(self):
        """Average tenure ≥ 1.5 yrs → not a frequent switcher."""
        roles = [
            _role("Dev", "2018-01", "2020-01"),   # 24 months
            _role("Lead", "2020-06", "2023-06"),   # 36 months
        ]
        result = compute_experience(roles)
        assert not result.tenure.is_frequent_switcher
        assert result.tenure.avg_tenure_months == 30.0  # (24+36)/2
        assert not result.tenure.insufficient_history

    def test_frequent_switcher_flagged(self):
        """Average tenure < 1.5 yrs → flagged."""
        roles = [
            _role("Job A", "2020-01", "2020-10"),  # 9 months
            _role("Job B", "2021-01", "2021-10"),  # 9 months
        ]
        result = compute_experience(roles)
        assert result.tenure.is_frequent_switcher
        assert result.tenure.avg_tenure_months == 9.0
        assert result.tenure.flag_message is not None
        assert "1.5" in result.tenure.flag_message

    def test_exactly_at_threshold_not_flagged(self):
        """Avg tenure of exactly 18 months (1.5 yrs) should not trigger the flag."""
        roles = [
            _role("Job A", "2020-01", "2021-07"),  # 18 months
            _role("Job B", "2022-01", "2023-07"),  # 18 months
        ]
        result = compute_experience(roles)
        assert not result.tenure.is_frequent_switcher

    def test_fewer_than_two_completed_roles_insufficient(self):
        """< 2 completed permanent roles → insufficient_history."""
        roles = [_role("Only Job", "2020-01", "2022-01")]
        result = compute_experience(roles)
        assert result.tenure.insufficient_history
        assert result.tenure.is_frequent_switcher is False
        assert result.tenure.flag_message is not None

    def test_zero_completed_roles_insufficient(self):
        roles = [_role("Current", "2022-01", None, is_current=True)]
        result = compute_experience(roles)
        assert result.tenure.insufficient_history

    def test_internship_excluded_from_tenure(self):
        """Internships must not count toward the tenure average."""
        roles = [
            _role("Internship", "2019-06", "2019-12", role_type="internship"),  # 6 months
            _role("FTE A", "2020-01", "2021-07"),   # 18 months
            _role("FTE B", "2021-09", "2023-03"),   # 18 months
        ]
        result = compute_experience(roles)
        # Only FTE A and FTE B qualify — avg = 18 months → not a switcher
        assert not result.tenure.is_frequent_switcher
        assert result.tenure.avg_tenure_months == 18.0
        assert "Internship" in result.tenure.excluded_role_titles

    def test_contract_excluded_from_tenure(self):
        roles = [
            _role("Contract", "2019-01", "2019-06", role_type="contract"),
            _role("FTE A", "2020-01", "2020-07"),   # 6 months
            _role("FTE B", "2020-09", "2021-03"),   # 6 months
        ]
        result = compute_experience(roles)
        assert "Contract" in result.tenure.excluded_role_titles
        assert result.tenure.is_frequent_switcher  # 6 months avg < 18 months

    def test_current_role_excluded_from_tenure_calc(self):
        """Current role has no end date — must not count for tenure."""
        roles = [
            _role("Past A", "2018-01", "2020-01"),  # 24 months
            _role("Current", "2020-06", None, is_current=True),
        ]
        result = compute_experience(roles)
        # Only "Past A" is a completed permanent role → insufficient (< 2)
        assert result.tenure.insufficient_history

    def test_qualifying_titles_in_result(self):
        roles = [
            _role("Engineer", "2019-01", "2021-01"),
            _role("Lead", "2021-06", "2023-06"),
        ]
        result = compute_experience(roles)
        assert "Engineer" in result.tenure.qualifying_role_titles
        assert "Lead" in result.tenure.qualifying_role_titles
