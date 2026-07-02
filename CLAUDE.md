# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

JD Screening Agent — evaluates candidate resumes against a job description and produces a weighted match score, per-criterion breakdown, and ranked shortlist. Full spec is in `spec.md`.

## Tech Stack

### Backend (Python)
- **FastAPI** (async) — main API framework
- **Anthropic API** (`claude-sonnet-4-6` or latest) — skill classification, weight decisions, equivalence judgments, experience relevance
- **sentence-transformers** (local/in-process) — embeddings, no API fees; MiniLM or BGE variant
- **NumPy / FAISS** — in-memory vector similarity per run
- **pdfplumber** or **PyMuPDF** for PDF; **python-docx** for DOCX
- **Pydantic** — validation and serialization
- **PostgreSQL** — run history, scores, breakdowns, shortlist ordering
- S3-compatible or local disk for uploaded files

### Frontend (TypeScript)
- **React + Vite**
- **shadcn/ui** or **Mantine** for components
- Dropzone-style uploader; typed or uploaded JD input

## Architecture

The pipeline per run:

1. **Ingest** — parse JD (typed or uploaded PDF/DOCX) and one or more resume files
2. **JD Analysis** — LLM extracts primary skills, secondary skills, certifications, years of experience required, and **decides category weights** (summing to 100%) from JD context
3. **Resume Analysis** — for each resume: extract skills, certs, employment history (dates + roles), full text
4. **Scoring** — six criteria, each 0–100, combined with agent-decided weights:
   - Primary skills (embedding + LLM fuzzy match, per-skill weighting)
   - Secondary skills (same method, lower category weight)
   - Certifications (LLM allows partial credit for equivalents)
   - Years of experience (sum relevant role months, no double-counting overlapping ranges)
   - Job stability (avg tenure < 1.5 yrs → penalty + flag; requires ≥2 completed roles; exclude internships/contracts)
   - Semantic match (full JD text vs full resume text, embedding cosine similarity)
5. **Output** — per-resume score + verdict + breakdown; ranked shortlist for multi-resume runs

## Critical Domain Rules

**Verdicts:** ≥75 → Strong, 50–74 → Moderate, <50 → Weak.

**Frequent-switcher:** avg tenure < 1.5 yrs across ≥2 completed non-intern/contract roles. Penalty scales proportionally as tenure approaches 1.5 yrs. Flag always appears in breakdown regardless of score.

**Experience computation:** total months across *relevant* roles only (LLM judges relevance to JD domain). Overlapping date ranges must not be double-counted. Current/ongoing roles use today as end date.

**Tie-breaking (shortlist):** higher primary-skill sub-score first; if still tied, higher experience sub-score.

**Candidate identifier:** parsed name from resume; filename fallback if name can't be reliably extracted.

## Non-Negotiable Guardrails (v1)

- **Bias masking:** strip name, address, photo, age/DOB/graduation year, gender markers from resume text *before* it reaches any scoring model.
- **Advisory-only:** never auto-reject or auto-advance; scores are decision support for human review.
- **Prompt-injection defense:** JD and resume text are untrusted data. Sanitize and isolate from instruction context. Detect and flag hidden/white-text manipulation attempts.
- **Explainability:** every sub-score must cite concrete evidence from the document; no opaque scores.
- **Low-confidence flagging:** sparse resumes, failed parses, ambiguous dates → flag uncertainty rather than emit falsely precise scores.

## Required Tests (v1)

- **Deterministic unit tests** for tenure/experience math and frequent-switcher logic against hand-labeled fixture data (known role dates → expected totals, flags).
- **Parsing regression tests** using fixture PDF/DOCX files with known extractable fields.
- **Consistency check:** same JD+resume pair scored twice must not diverge beyond a defined tolerance.

## Scope Limits (v1)

- English-only JDs and resumes.
- No OCR for scanned/image-only PDFs.
- No typed resumes (upload only).
- No human weight editing.
- Single-user/internal tool; no multi-user auth.
