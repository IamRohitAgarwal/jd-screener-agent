"""Parser unit tests — no DB or network required."""
import io

import pytest

from app.services.parser import (
    EmptyDocumentError,
    ParsedDocument,
    UnreadableDocumentError,
    UnsupportedFormatError,
    parse_file,
)


# ---------------------------------------------------------------------------
# Helpers to generate in-memory test fixtures
# ---------------------------------------------------------------------------

def _make_pdf(text: str) -> bytes:
    import fitz

    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 100), text)
    return doc.tobytes()


def _make_blank_pdf() -> bytes:
    """PDF with a page but no text."""
    import fitz

    doc = fitz.open()
    doc.new_page()
    return doc.tobytes()


def _make_docx(text: str) -> bytes:
    from docx import Document

    doc = Document()
    doc.add_paragraph(text)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _make_empty_docx() -> bytes:
    from docx import Document

    doc = Document()
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# PDF tests
# ---------------------------------------------------------------------------

class TestParsePdf:
    def test_valid_pdf_returns_parsed_document(self):
        content = _make_pdf("Python developer with 5 years FastAPI experience")
        result = parse_file(content, "resume.pdf")
        assert isinstance(result, ParsedDocument)
        assert result.format == "pdf"
        assert result.filename == "resume.pdf"
        assert "Python" in result.text

    def test_valid_pdf_extracts_all_text(self):
        content = _make_pdf("Kubernetes Docker React Node.js")
        result = parse_file(content, "jd.pdf")
        for keyword in ("Kubernetes", "Docker", "React"):
            assert keyword in result.text

    def test_corrupted_pdf_raises_unreadable(self):
        with pytest.raises(UnreadableDocumentError):
            parse_file(b"this is definitely not a pdf", "bad.pdf")

    def test_empty_pdf_raises_empty(self):
        with pytest.raises(EmptyDocumentError):
            parse_file(_make_blank_pdf(), "blank.pdf")

    def test_page_count_is_populated(self):
        content = _make_pdf("some text")
        result = parse_file(content, "resume.pdf")
        assert result.page_count == 1


# ---------------------------------------------------------------------------
# DOCX tests
# ---------------------------------------------------------------------------

class TestParseDocx:
    def test_valid_docx_returns_parsed_document(self):
        content = _make_docx("Software Engineer with React and TypeScript")
        result = parse_file(content, "cv.docx")
        assert isinstance(result, ParsedDocument)
        assert result.format == "docx"
        assert "React" in result.text

    def test_empty_docx_raises_empty(self):
        with pytest.raises(EmptyDocumentError):
            parse_file(_make_empty_docx(), "empty.docx")

    def test_corrupted_docx_raises_unreadable(self):
        with pytest.raises(UnreadableDocumentError):
            parse_file(b"not a zip / not a docx", "bad.docx")


# ---------------------------------------------------------------------------
# Unsupported format tests
# ---------------------------------------------------------------------------

class TestUnsupportedFormat:
    @pytest.mark.parametrize("filename", ["resume.txt", "cv.xlsx", "jd.doc", "data.png"])
    def test_unsupported_extension_raises(self, filename):
        with pytest.raises(UnsupportedFormatError):
            parse_file(b"some bytes", filename)
