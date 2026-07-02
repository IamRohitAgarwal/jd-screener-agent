"""API integration tests for /runs endpoints (uses in-memory SQLite)."""
import io

import pytest


# ---------------------------------------------------------------------------
# Helpers — reuse from test_parser helpers (inline to keep tests self-contained)
# ---------------------------------------------------------------------------

def _make_pdf(text: str) -> bytes:
    import fitz

    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 100), text)
    return doc.tobytes()


def _make_docx(text: str) -> bytes:
    from docx import Document

    doc = Document()
    doc.add_paragraph(text)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# POST /runs
# ---------------------------------------------------------------------------

class TestCreateRun:
    async def test_typed_jd_with_pdf_resume(self, client):
        resume = _make_pdf("Python developer FastAPI 5 years")
        resp = await client.post(
            "/runs",
            data={"jd_text": "Looking for a Python developer with FastAPI experience"},
            files={"resume_files": ("resume.pdf", resume, "application/pdf")},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "id" in data
        assert data["status"] == "pending"
        assert len(data["candidates"]) == 1
        assert data["candidates"][0]["parse_error"] is None

    async def test_uploaded_jd_with_docx_resume(self, client):
        jd = _make_pdf("Senior React developer with TypeScript")
        resume = _make_docx("Front-end developer React TypeScript 3 years")
        resp = await client.post(
            "/runs",
            files={
                "jd_file": ("jd.pdf", jd, "application/pdf"),
                "resume_files": ("resume.docx", resume, "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "pending"

    async def test_multiple_resumes(self, client):
        resume1 = _make_pdf("Python developer 3 years")
        resume2 = _make_docx("Java developer 5 years")
        resp = await client.post(
            "/runs",
            data={"jd_text": "Backend developer needed"},
            files=[
                ("resume_files", ("r1.pdf", resume1, "application/pdf")),
                ("resume_files", ("r2.docx", resume2, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")),
            ],
        )
        assert resp.status_code == 200
        assert len(resp.json()["candidates"]) == 2

    async def test_bad_resume_recorded_not_aborted(self, client):
        """A corrupted resume should store parse_error but not fail the whole run."""
        good = _make_pdf("Python developer")
        resp = await client.post(
            "/runs",
            data={"jd_text": "Python role"},
            files=[
                ("resume_files", ("good.pdf", good, "application/pdf")),
                ("resume_files", ("bad.pdf", b"not a pdf", "application/pdf")),
            ],
        )
        assert resp.status_code == 200
        candidates = resp.json()["candidates"]
        assert len(candidates) == 2
        errors = [c["parse_error"] for c in candidates]
        assert any(e is None for e in errors)
        assert any(e is not None for e in errors)

    async def test_no_jd_returns_400(self, client):
        resume = _make_pdf("Python developer")
        resp = await client.post(
            "/runs",
            files={"resume_files": ("r.pdf", resume, "application/pdf")},
        )
        assert resp.status_code == 400

    async def test_both_jd_text_and_jd_file_returns_400(self, client):
        jd_file = _make_pdf("JD content")
        resume = _make_pdf("Resume content")
        resp = await client.post(
            "/runs",
            data={"jd_text": "some text"},
            files={
                "jd_file": ("jd.pdf", jd_file, "application/pdf"),
                "resume_files": ("r.pdf", resume, "application/pdf"),
            },
        )
        assert resp.status_code == 400

    async def test_unreadable_jd_file_returns_422(self, client):
        resume = _make_pdf("Python developer")
        resp = await client.post(
            "/runs",
            files={
                "jd_file": ("jd.pdf", b"not a pdf", "application/pdf"),
                "resume_files": ("r.pdf", resume, "application/pdf"),
            },
        )
        assert resp.status_code == 422

    async def test_empty_typed_jd_returns_400(self, client):
        resume = _make_pdf("Python developer")
        resp = await client.post(
            "/runs",
            data={"jd_text": "   "},
            files={"resume_files": ("r.pdf", resume, "application/pdf")},
        )
        assert resp.status_code == 400


# ---------------------------------------------------------------------------
# GET /runs and GET /runs/{run_id}
# ---------------------------------------------------------------------------

class TestGetRun:
    async def _create_run(self, client) -> str:
        resume = _make_pdf("Python developer")
        resp = await client.post(
            "/runs",
            data={"jd_text": "Python role"},
            files={"resume_files": ("r.pdf", resume, "application/pdf")},
        )
        return resp.json()["id"]

    async def test_get_existing_run(self, client):
        run_id = await self._create_run(client)
        resp = await client.get(f"/runs/{run_id}")
        assert resp.status_code == 200
        assert resp.json()["id"] == run_id

    async def test_get_nonexistent_run_returns_404(self, client):
        resp = await client.get("/runs/00000000-0000-0000-0000-000000000000")
        assert resp.status_code == 404

    async def test_list_runs_returns_all(self, client):
        await self._create_run(client)
        await self._create_run(client)
        resp = await client.get("/runs")
        assert resp.status_code == 200
        assert len(resp.json()) >= 2


# ---------------------------------------------------------------------------
# DELETE /runs/{run_id}
# ---------------------------------------------------------------------------

class TestDeleteRun:
    async def test_delete_removes_run(self, client):
        resume = _make_pdf("Python developer")
        create_resp = await client.post(
            "/runs",
            data={"jd_text": "Python role"},
            files={"resume_files": ("r.pdf", resume, "application/pdf")},
        )
        run_id = create_resp.json()["id"]

        del_resp = await client.delete(f"/runs/{run_id}")
        assert del_resp.status_code == 204

        get_resp = await client.get(f"/runs/{run_id}")
        assert get_resp.status_code == 404

    async def test_delete_nonexistent_returns_404(self, client):
        resp = await client.delete("/runs/00000000-0000-0000-0000-000000000000")
        assert resp.status_code == 404
