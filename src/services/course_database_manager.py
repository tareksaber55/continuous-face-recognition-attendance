import asyncio
import hashlib
import logging
import numpy as np
from pathlib import Path
from helpers.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()
SRC_DIR = Path(__file__).resolve().parent.parent

class CourseDatabaseManager:

    def __init__(self, backend_client, cache_dir = "cashed_database"):

        self.backend_client = backend_client
        self.cache_dir = SRC_DIR / cache_dir

        self.cache_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.locks = {}

    def _get_lock(self, course_id):

        if course_id not in self.locks:
            self.locks[course_id] = asyncio.Lock()

        return self.locks[course_id]

    def _cache_path(self, course_id: str) -> Path:
        # Hashed so that any course ID ("AI/ML", "../x", "CON") gives a safe,
        # unique filename, including on case-insensitive filesystems.
        digest = hashlib.sha256(course_id.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.npz"

    async def get_course_database(
        self,
        course_id: str,
        re_download: bool = False
    ):

        async with self._get_lock(course_id):

            cache_path = self._cache_path(course_id)

            if not re_download and cache_path.exists():

                try:
                    return await asyncio.to_thread(
                        self._load_cache,
                        cache_path
                    )

                except Exception:
                    logger.exception(
                        "Invalid course cache: %s",
                        course_id
                    )

            # Download from backend
            response = await self.backend_client.get_course_database(
                course_id
            )

            student_ids = response["students_ids"]
            embeddings = np.array(response["embeddings"],dtype=np.float32)

            if not np.all(np.isfinite(embeddings)):
                raise ValueError("Invalid embedding values")

            expected_dim = settings.EMBEDDINGS_DIM

            if embeddings.shape[1] != expected_dim:
                raise ValueError("Embedding dimension mismatch")


            database = {
                "course_id": course_id,
                "model": response["model"],
                "student_ids": np.asarray(student_ids),
                "embeddings": embeddings,
            }

            await asyncio.to_thread(
                self._save_cache,
                cache_path,
                database
            )

            return database

    @staticmethod
    def _save_cache(path, database):

        temp_path = path.with_name(path.name + ".tmp.npz")

        np.savez_compressed(
            temp_path,
            course_id=database["course_id"],
            model=database["model"],
            student_ids=database["student_ids"],
            embeddings=database["embeddings"]
        )

        temp_path.replace(path)

    @staticmethod
    def _load_cache(path):

        with np.load(path, allow_pickle=False) as data:

            student_ids = data["student_ids"]
            embeddings = data["embeddings"]

            if embeddings.ndim != 2:
                raise ValueError(f"Expected 2D embeddings, got {embeddings.shape}")
            if embeddings.shape[0] != len(student_ids):
                raise ValueError("student_ids / embeddings length mismatch")
            if embeddings.shape[1] != settings.EMBEDDINGS_DIM:
                raise ValueError("Embedding dimension mismatch")
            if not np.all(np.isfinite(embeddings)):
                raise ValueError("Invalid cached embeddings")

            return {
                "course_id": str(data["course_id"].item()),
                "model": str(data["model"].item()),
                "student_ids": student_ids.copy(),
                "embeddings": embeddings.copy()
            }
        
