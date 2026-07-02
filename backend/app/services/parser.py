import io
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


class ParseError(Exception):
    pass


class UnsupportedFormatError(ParseError):
    pass


class EmptyDocumentError(ParseError):
    pass


class UnreadableDocumentError(ParseError):
    pass


@dataclass
class ParsedDocument:
    text: str
    filename: str
    format: Literal["pdf", "docx"]
    page_count: int | None = None


_SUPPORTED = {".pdf", ".docx"}


def parse_file(content: bytes, filename: str) -> ParsedDocument:
    """Extract text from a PDF or DOCX byte payload.

    Raises:
        UnsupportedFormatError: file extension is not .pdf or .docx
        EmptyDocumentError: file parsed successfully but contains no extractable text
        UnreadableDocumentError: file is corrupted, password-protected, or otherwise unreadable
    """
    ext = Path(filename).suffix.lower()
    if ext not in _SUPPORTED:
        raise UnsupportedFormatError(
            f"Unsupported file type {ext!r}. Only PDF and DOCX are accepted."
        )
    if ext == ".pdf":
        return _parse_pdf(content, filename)
    return _parse_docx(content, filename)


def _parse_pdf(content: bytes, filename: str) -> ParsedDocument:
    text: str | None = None
    page_count: int | None = None

    # Primary: pdfplumber
    try:
        import pdfplumber

        with pdfplumber.open(io.BytesIO(content)) as pdf:
            pages = [page.extract_text() or "" for page in pdf.pages]
            text = "\n".join(pages).strip()
            page_count = len(pdf.pages)
    except Exception:
        text = None

    # Fallback: PyMuPDF
    if not text:
        try:
            import fitz

            doc = fitz.open(stream=content, filetype="pdf")
            if doc.is_encrypted:
                raise UnreadableDocumentError(
                    f"{filename!r} is password-protected and cannot be read."
                )
            pages = [page.get_text() for page in doc]
            text = "\n".join(pages).strip()
            page_count = len(doc)
        except UnreadableDocumentError:
            raise
        except Exception:
            raise UnreadableDocumentError(
                f"{filename!r} could not be read — it may be corrupted or password-protected."
            )

    if not text:
        raise EmptyDocumentError(
            f"{filename!r} contains no extractable text. "
            "Scanned/image-only PDFs are not supported in v1."
        )

    return ParsedDocument(text=text, filename=filename, format="pdf", page_count=page_count)


def _parse_docx(content: bytes, filename: str) -> ParsedDocument:
    try:
        from docx import Document

        doc = Document(io.BytesIO(content))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        # Also pull text from tables
        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    cell_text = cell.text.strip()
                    if cell_text:
                        paragraphs.append(cell_text)
        text = "\n".join(paragraphs).strip()
    except Exception as e:
        raise UnreadableDocumentError(
            f"{filename!r} could not be read — it may be corrupted or not a valid DOCX file. ({e})"
        )

    if not text:
        raise EmptyDocumentError(f"{filename!r} contains no extractable text.")

    return ParsedDocument(text=text, filename=filename, format="docx")
