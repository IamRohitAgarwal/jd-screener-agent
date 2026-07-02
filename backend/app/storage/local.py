import asyncio
import shutil
import uuid
from pathlib import Path

from app.core.config import settings


class LocalStorage:
    def __init__(self, base_path: str | Path) -> None:
        self.base_path = Path(base_path)
        self.base_path.mkdir(parents=True, exist_ok=True)

    async def save(self, run_id: uuid.UUID, filename: str, content: bytes) -> str:
        """Save file content under uploads/<run_id>/<filename> and return the path string."""
        run_dir = self.base_path / str(run_id)
        run_dir.mkdir(parents=True, exist_ok=True)
        safe_name = Path(filename).name  # strip any path traversal
        dest = run_dir / safe_name
        await asyncio.to_thread(dest.write_bytes, content)
        return str(dest)

    async def delete_run(self, run_id: uuid.UUID) -> None:
        """Remove all stored files for a run."""
        run_dir = self.base_path / str(run_id)
        if run_dir.exists():
            await asyncio.to_thread(shutil.rmtree, run_dir)


_storage: LocalStorage | None = None


def get_storage() -> LocalStorage:
    global _storage
    if _storage is None:
        _storage = LocalStorage(settings.storage_local_path)
    return _storage
