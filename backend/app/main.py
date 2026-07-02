import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text

from app.api.runs import router as runs_router
from app.core.config import settings
from app.core.logging_config import configure_logging
from app.db.session import engine
from app.storage.local import get_storage

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging(log_level="INFO")
    logger.info(
        "JD Screener starting",
        extra={"storage_backend": settings.storage_backend, "llm_model": settings.llm_model},
    )

    # Validate storage directory exists (creates it if missing)
    get_storage()

    # Verify DB is reachable — fail fast with a clear message rather than a
    # confusing error on the first request.
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        logger.info("Database connection verified")
    except Exception as exc:
        logger.critical(
            "Cannot connect to database — check DATABASE_URL",
            extra={"error": str(exc)},
        )
        raise RuntimeError(
            f"Database unreachable at startup. Check DATABASE_URL. Original error: {exc}"
        ) from exc

    yield

    logger.info("JD Screener shutting down")
    await engine.dispose()


app = FastAPI(title="JD Screener Agent", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",   # Vite dev server
        "http://localhost:80",     # Docker nginx
        "http://localhost",        # Docker nginx (default port)
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(runs_router)


@app.get("/health")
async def health():
    return {"status": "ok", "storage_backend": settings.storage_backend}
