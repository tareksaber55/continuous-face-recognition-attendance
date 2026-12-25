import asyncio
import hashlib
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np

from exceptions.BackendExceptions import InvalidBackendResponseError
from helpers.config import SRC_DIR, get_settings
from utils.embeddings import l2_normalize

logger = logging.getLogger(__name__)
settings = get_settings()


class CourseDatabaseManager:
    """Downloads course face databases and caches them on disk."""

    def __init__(self, backend_client, cache_dir: str = "cashed_database"):
        self.backend_client = backend_client
        self.cache_dir = SRC_DIR / cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        # One lock per course, so a course is downloaded only once at a time.
        self.locks: defaultdict[str, asyncio.Lock] = defaultdict(asyncio.Lock)

    def _cache_path(self, course_id: str) -> Path:
        # Hashed so that any course ID ("AI/ML", "../x", "CON") gives a safe,
        # unique filename, including on case-insensitive filesystems.
        digest = hashlib.sha256(course_id.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.npz"

    async def get_course_database(self, course_id: str, re_download: bool = False) -> dict:
        async with self.locks[course_id]:
            cache_path = self._cache_path(course_id)

            if not re_download and cache_path.exists():
                try:
                    return await asyncio.to_thread(self._load_cache, cache_path)
                except Exception:
                    logger.exception("Invalid course cache: %s", course_id)

            response = await self.backend_client.get_course_database(course_id)

            try:
                database = self._build_database(
                    course_id=course_id,
                    model=response["model"],
                    student_ids=response["students_ids"],
                    embeddings=response["embeddings"],
                )
            except (ValueError, TypeError) as e:
                raise InvalidBackendResponseError(str(e)) from e

            await asyncio.to_thread(self._save_cache, cache_path, database)
            return database

    @staticmethod
    def _build_database(course_id, model, student_ids, embeddings) -> dict:
        """Validate and normalize the data, whether it was downloaded or cached."""
        # IDs are always strings: the API reports attendance keyed by string.
        student_ids = np.asarray([str(s) for s in student_ids])
        embeddings = np.asarray(embeddings, dtype=np.float32)

        if embeddings.ndim != 2:
            raise ValueError(f"Expected 2D embeddings, got {embeddings.shape}")
        if len(embeddings) != len(student_ids):
            raise ValueError("student_ids / embeddings length mismatch")
        if embeddings.shape[1] != settings.EMBEDDINGS_DIM:
            raise ValueError("Embedding dimension mismatch")
        if not np.all(np.isfinite(embeddings)):
            raise ValueError("Invalid embedding values")

        return {
            "course_id": str(course_id),
            "model": str(model),
            "student_ids": student_ids,
            # Unit length, so that a dot product is the cosine similarity.
            "embeddings": l2_normalize(embeddings),
        }

    @staticmethod
    def _save_cache(path: Path, database: dict) -> None:
        temp_path = path.with_name(path.name + ".tmp.npz")
        try:
            np.savez_compressed(temp_path, **database)
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)

    @classmethod
    def _load_cache(cls, path: Path) -> dict:
        with np.load(path, allow_pickle=False) as data:
            return cls._build_database(
                course_id=data["course_id"].item(),
                model=data["model"].item(),
                student_ids=data["student_ids"].tolist(),
                embeddings=data["embeddings"],
            )
