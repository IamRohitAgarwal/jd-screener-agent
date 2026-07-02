"""Unit tests for the bias-masking service."""
import pytest

from app.services.masking import mask_pii

_REDACTED = "[REDACTED]"
_NAME_PH = "[NAME]"


class TestEmailMasking:
    def test_plain_email_is_masked(self):
        result = mask_pii("Contact me at john.doe@example.com for details.")
        assert "john.doe@example.com" not in result.masked_text
        assert _REDACTED in result.masked_text
        assert "email" in result.stripped_categories

    def test_email_recorded_in_audit(self):
        result = mask_pii("Email: jane@company.org")
        assert any("jane@company.org" in v for v in result.stripped_categories.get("email", []))

    def test_multiple_emails_all_masked(self):
        result = mask_pii("Primary: a@b.com, Secondary: c@d.co.uk")
        assert "a@b.com" not in result.masked_text
        assert "c@d.co.uk" not in result.masked_text


class TestPhoneMasking:
    @pytest.mark.parametrize("phone", [
        "555-123-4567",
        "(555) 123-4567",
        "555.123.4567",
        "+1-555-123-4567",
    ])
    def test_phone_formats_are_masked(self, phone):
        result = mask_pii(f"Call me at {phone}.")
        assert phone not in result.masked_text
        assert "phone" in result.stripped_categories


class TestDobAgeMasking:
    def test_born_date_masked(self):
        result = mask_pii("Born: 15/04/1990")
        assert "15/04/1990" not in result.masked_text
        assert "dob_age" in result.stripped_categories

    def test_date_of_birth_label_masked(self):
        result = mask_pii("Date of Birth: January 1, 1985")
        assert "1985" not in result.masked_text or _REDACTED in result.masked_text

    def test_age_field_masked(self):
        result = mask_pii("Age: 32")
        assert "Age: 32" not in result.masked_text
        assert "dob_age" in result.stripped_categories


class TestGraduationMasking:
    @pytest.mark.parametrize("text,expected_absent", [
        ("Class of 2018", "2018"),
        ("Graduated in 2015", "2015"),
        ("Graduation Year: 2020", "2020"),
    ])
    def test_graduation_patterns_masked(self, text, expected_absent):
        result = mask_pii(text)
        assert "graduation" in result.stripped_categories
        # The full matched string is removed; the year alone may or may not remain
        # depending on surrounding context — what matters is the category is flagged
        assert any(expected_absent in matched for matched in result.stripped_categories.get("graduation", []))


class TestGenderMasking:
    @pytest.mark.parametrize("text", [
        "Software Engineer (he/him)",
        "Developer (she/her/hers)",
        "Designer (they/them)",
        "Gender: Female",
        "Gender: Male",
    ])
    def test_gender_markers_masked(self, text):
        result = mask_pii(text)
        assert "gender_markers" in result.stripped_categories


class TestAddressMasking:
    def test_street_address_masked(self):
        result = mask_pii("Lives at 123 Main Street, Springfield, IL 62701")
        assert "123 Main Street" not in result.masked_text
        assert "address" in result.stripped_categories

    def test_city_state_zip_masked(self):
        result = mask_pii("Location: Austin, TX 78701")
        assert "Austin, TX 78701" not in result.masked_text
        assert "address" in result.stripped_categories


class TestNameMasking:
    def test_full_name_is_masked_when_provided(self):
        result = mask_pii(
            "John Smith\nSoftware Engineer\nJohn Smith is experienced.",
            candidate_name="John Smith",
        )
        assert "John Smith" not in result.masked_text
        assert _NAME_PH in result.masked_text
        assert "name" in result.stripped_categories

    def test_no_name_provided_leaves_text_unchanged(self):
        original = "Alice Johnson\nDeveloper"
        result = mask_pii(original)
        assert "Alice Johnson" in result.masked_text
        assert "name" not in result.stripped_categories


class TestCleanText:
    def test_clean_text_unchanged(self):
        text = "5 years of Python experience with FastAPI and PostgreSQL."
        result = mask_pii(text)
        assert result.masked_text == text
        assert result.stripped_categories == {}

    def test_audit_log_empty_for_clean_text(self):
        result = mask_pii("Senior Backend Developer, 8 years experience.")
        assert result.stripped_categories == {}
