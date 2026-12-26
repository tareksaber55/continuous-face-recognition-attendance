class BackendError(Exception):
    """Base error for every failure while talking to the backend."""


class BackendUnavailableError(BackendError):
    """The backend could not be reached or kept failing with a server error."""


class BackendRequestError(BackendError):
    """The backend refused the request (non-retryable status code)."""

    def __init__(self, status_code: int, message: str) -> None:
        self.status_code = status_code
        super().__init__(message)


class CourseNotFoundError(BackendRequestError):
    """The requested course does not exist on the backend."""


class InvalidBackendResponseError(BackendError):
    """The backend answered, but not in the expected format."""