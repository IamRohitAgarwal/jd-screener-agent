import uuid

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.db.models import Candidate, Run
from app.db.session import get_db
from app.models.run import CandidateResponse, RunResponse, RunSummary
from app.services.parser import ParseError, parse_file
from app.services.pipeline import run_pipeline
from app.storage.local import LocalStorage, get_storage

router = APIRouter(prefix="/runs", tags=["runs"])


@router.post("", response_model=RunResponse)
async def create_run(
    background_tasks: BackgroundTasks,
    jd_text: str | None = Form(default=None),
    jd_file: UploadFile | None = File(default=None),
    resume_files: list[UploadFile] = File(...),
    db: AsyncSession = Depends(get_db),
    storage: LocalStorage = Depends(get_storage),
):
    # --- validate JD input ---
    has_text = jd_text and jd_text.strip()
    has_file = jd_file is not None and jd_file.filename

    if not has_text and not has_file:
        raise HTTPException(status_code=400, detail="Provide either jd_text or jd_file.")
    if has_text and has_file:
        raise HTTPException(
            status_code=400, detail="Provide either jd_text or jd_file, not both."
        )
    if not resume_files:
        raise HTTPException(status_code=400, detail="At least one resume file is required.")

    run = Run()

    # --- process JD ---
    if has_text:
        run.jd_text = jd_text.strip()
    else:
        jd_content = await jd_file.read()
        try:
            parsed_jd = parse_file(jd_content, jd_file.filename)
        except ParseError as exc:
            raise HTTPException(status_code=422, detail=f"JD file error: {exc}")
        run.jd_text = parsed_jd.text
        run.jd_file_path = await storage.save(run.id, jd_file.filename, jd_content)

    db.add(run)
    await db.flush()  # write run row so candidates can reference its id

    # --- process resumes ---
    candidates: list[Candidate] = []
    for upload in resume_files:
        content = await upload.read()
        candidate = Candidate(run_id=run.id, filename=upload.filename or "unknown")
        try:
            parse_file(content, upload.filename or "unknown")
            candidate.file_path = await storage.save(run.id, upload.filename, content)
        except ParseError as exc:
            candidate.parse_error = str(exc)
        candidates.append(candidate)

    db.add_all(candidates)
    await db.commit()

    background_tasks.add_task(run_pipeline, run.id)

    # reload with candidates eagerly fetched
    result = await db.execute(
        select(Run).options(selectinload(Run.candidates)).where(Run.id == run.id)
    )
    return result.scalar_one()


@router.get("", response_model=list[RunSummary])
async def list_runs(db: AsyncSession = Depends(get_db)):
    result = await db.execute(select(Run).order_by(Run.created_at.desc()))
    runs = result.scalars().all()

    summaries = []
    for run in runs:
        count_result = await db.execute(
            select(func.count()).where(Candidate.run_id == run.id)
        )
        summaries.append(
            RunSummary(
                id=run.id,
                status=run.status,
                created_at=run.created_at,
                candidate_count=count_result.scalar_one(),
            )
        )
    return summaries


@router.get("/{run_id}", response_model=RunResponse)
async def get_run(run_id: uuid.UUID, db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(Run).options(selectinload(Run.candidates)).where(Run.id == run_id)
    )
    run = result.scalar_one_or_none()
    if run is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    return run


@router.delete("/{run_id}", status_code=204)
async def delete_run(
    run_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    storage: LocalStorage = Depends(get_storage),
):
    result = await db.execute(select(Run).where(Run.id == run_id))
    run = result.scalar_one_or_none()
    if run is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    await storage.delete_run(run_id)
    await db.delete(run)
    await db.commit()
