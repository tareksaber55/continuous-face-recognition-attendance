import asyncio
import logging
# URL-encodes the course ID to make it safe for use in a URL eg AI/ML->AI%2FML .
from urllib.parse import quote
# HTTP library used to send asynchronous requests.
import httpx

from exceptions.BackendExceptions import (
    BackendRequestError,
    BackendUnavailableError,
    CourseNotFoundError,
    InvalidBackendResponseError,
)

logger = logging.getLogger(__name__)


class BackendClient:
    """
    Async HTTP client for the university / attendance backend.
    """

    REQUIRED_KEYS = ("students_ids", "embeddings", "model")

    def __init__(
        self,
        base_url: str,
        course_database_path: str,
        api_key: str | None = None,
        timeout: float = 30.0,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        headers = {"Accept": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        self.course_database_path = course_database_path
        self.max_retries = max(1, max_retries)  # total attempts
        self.retry_delay = retry_delay
        self.client = httpx.AsyncClient(
            base_url=base_url,
            headers=headers,
            timeout=timeout,
            transport=transport,  # lets tests use httpx.MockTransport
        )

    async def get_course_database(self, course_id: str) -> dict:
        """
        Return {"students_ids": [...], "embeddings": [[...], ...], "model": "..."}
        where embeddings[i] belongs to students_ids[i].
        """
        if course_id in ("", ".", ".."):
            raise ValueError(f"Invalid course id: {course_id!r}")

        path = self.course_database_path.format(
            course_id=quote(course_id, safe="")
        )
        response = await self._get(path)

        if response.status_code == 404:
            raise CourseNotFoundError(404, f"Course not found: {course_id}")
        if not response.is_success:
            raise BackendRequestError(
                response.status_code,
                f"Backend returned {response.status_code} for course {course_id}",
            )

        try:
            data = response.json()
        except ValueError as e:
            raise InvalidBackendResponseError("Response is not valid JSON") from e

        self._validate(data)
        return data

    async def _get(self, path: str) -> httpx.Response:
        """GET with retries on network errors and 5xx responses."""
        for attempt in range(1, self.max_retries + 1):
            try:
                response = await self.client.get(path)
                if response.status_code < 500:
                    return response
                error = f"server error {response.status_code}"
            except httpx.TransportError as e:
                error = f"{type(e).__name__}: {e}"

            logger.warning(
                "Backend request %s failed (attempt %d/%d): %s",
                path, attempt, self.max_retries, error,
            )
            if attempt < self.max_retries:
                await asyncio.sleep(self.retry_delay * 2 ** (attempt - 1))

        raise BackendUnavailableError(f"Backend unavailable: {error}")

    @classmethod
    def _validate(cls, data) -> None:
        if not isinstance(data, dict):
            raise InvalidBackendResponseError("Expected a JSON object")

        missing = [key for key in cls.REQUIRED_KEYS if key not in data]
        if missing:
            raise InvalidBackendResponseError(f"Missing keys: {', '.join(missing)}")

        ids, embeddings = data["students_ids"], data["embeddings"]
        if not isinstance(ids, list) or not isinstance(embeddings, list):
            raise InvalidBackendResponseError("students_ids and embeddings must be lists")
        if not ids:
            raise InvalidBackendResponseError("Course has no enrolled students")
        if len(ids) != len(embeddings):
            raise InvalidBackendResponseError("students_ids / embeddings length mismatch")

    async def aclose(self) -> None:
        await self.client.aclose()
