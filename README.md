# JD Screener Agent

Evaluates candidate resumes against a job description and produces a weighted match score, per-criterion breakdown, and a ranked shortlist. Skill extraction, weight decisions, and experience relevance are fully automated via Claude.

---

## Quick start (Docker)

The simplest path — runs backend, frontend, and PostgreSQL together:

```bash
# 1. Copy and fill in your API key
cp backend/.env.example backend/.env
# Edit backend/.env and set ANTHROPIC_API_KEY

# 2. Build and start
docker compose up --build

# 3. Open the app
open http://localhost        # frontend (port 80)
curl http://localhost:8000/health  # backend health check
```

Migrations run automatically on backend startup.

---

## Local development (without Docker)

### Prerequisites

- Python 3.13+
- Node 20+
- PostgreSQL 15+ running locally (or use `make dev-db` for a Docker container)

### Backend

```bash
# 1. Start the PostgreSQL container
make dev-db

# 2. Create and activate a virtual environment
cd backend
python -m venv .venv
source .venv/Scripts/activate   # Windows
# source .venv/bin/activate     # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt -r requirements-dev.txt

# 4. Configure environment
cp .env.example .env
# Edit .env and set ANTHROPIC_API_KEY

# 5. Run migrations
alembic upgrade head

# 6. Start the dev server
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

API available at `http://localhost:8000`. Interactive docs at `http://localhost:8000/docs`.

### Frontend

```bash
cd frontend
npm install
npm run dev
```

App available at `http://localhost:5173`.

---

## Environment variables

All variables are read from `backend/.env`. See `backend/.env.example` for a full list with descriptions.

| Variable | Required | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | Yes | Your Anthropic API key |
| `DATABASE_URL` | Yes | PostgreSQL async connection string (`postgresql+asyncpg://...`) |
| `STORAGE_LOCAL_PATH` | No | Directory for uploaded files (default: `./uploads`) |
| `LLM_MODEL` | No | Claude model to use (default: `claude-sonnet-4-6`) |
| `LLM_TIMEOUT` | No | Anthropic API call timeout in seconds (default: `60.0`) |
| `EMBEDDING_MODEL` | No | sentence-transformers model (default: `all-MiniLM-L6-v2`) |
| `FILE_RETENTION_DAYS` | No | Days before uploaded files are eligible for deletion (default: `30`) |

---

## Running tests

```bash
cd backend
# Set required env vars (tests use in-memory SQLite, no real DB needed)
export ANTHROPIC_API_KEY=test-key
export DATABASE_URL=sqlite+aiosqlite:///:memory:

pytest --cov=app --cov-report=term-missing
```

Or via Make:

```bash
make test
```

The test suite (236 tests) covers:
- Parser regression — PDF and DOCX with known content
- Deterministic experience/tenure math and frequent-switcher logic
- Scoring engine math, consistency, and shortlist tie-breaking
- Guardrails — prompt-injection defense, bias masking counterfactuals, advisory-only schema, low-confidence gating, 5-run consistency eval
- Pipeline integration — end-to-end run lifecycle with in-memory DB
- API contract — HTTP request/response shapes

---

## Make targets

| Target | Description |
|---|---|
| `make dev-db` | Start the PostgreSQL Docker container |
| `make dev-backend` | Start the FastAPI dev server with hot reload |
| `make dev-frontend` | Start the Vite dev server |
| `make test` | Run backend tests with coverage |
| `make migrate` | Apply pending Alembic migrations |
| `make migration msg="..."` | Generate a new Alembic migration |
| `make up` | Build and start the full stack with Docker Compose |
| `make down` | Stop and remove Docker Compose containers |

---

## Architecture overview

```
JD + Resumes
    │
    ▼
POST /runs  →  BackgroundTask
                    │
                    ├─ parse JD (PDF/DOCX or plain text)
                    ├─ analyze_jd()  →  LLM extracts skills, weights, certs
                    │
                    └─ for each resume:
                         ├─ parse (PDF/DOCX)
                         ├─ extract_candidate_name()  →  LLM (raw text)
                         ├─ mask_pii()  →  strip name, address, DOB, gender
                         ├─ analyze_resume()  →  LLM (masked text only)
                         ├─ compute_experience()  →  deterministic date math
                         ├─ match_skills()  →  embeddings + LLM confirmation
                         ├─ semantic_score()  →  embedding cosine similarity
                         └─ score_candidate()  →  6 weighted sub-scores

GET /runs/{id}  →  scores, breakdowns, shortlist
```

**Scoring criteria** (weights decided per-JD by the LLM):

| Criterion | Method |
|---|---|
| Primary skills | Embedding cosine + LLM fuzzy match, per-skill weighted |
| Secondary skills | Same method, lower category weight |
| Certifications | LLM partial-credit judgment |
| Experience | Deterministic date math, overlap-safe |
| Job stability | Avg tenure vs 1.5-year threshold; flags frequent switchers |
| Semantic match | Full-text cosine similarity |

**Verdicts:** ≥ 75 → Strong · 50–74 → Moderate · < 50 → Weak

---

## Guardrails

- **Bias masking** — name, address, DOB, graduation year, gender markers stripped before any LLM or embedding call
- **Prompt-injection defense** — JD and resume text isolated in `<JD_DATA>`/`<RESUME_DATA>` XML blocks; zero-width and control characters sanitized
- **Advisory-only** — scores are decision support; no auto-reject or auto-advance path exists
- **Low-confidence flagging** — sparse resumes and ambiguous dates flagged rather than scored silently
- **PII retention** — uploaded files stored under `uploads/<run_id>/`; deleted on `DELETE /runs/{id}`; server file paths never exposed in API responses
