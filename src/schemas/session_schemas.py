from pydantic import BaseModel, Field



class StartSessionRequest(BaseModel):
    session_id:str = None
    course_id: str = Field(min_length=1)
    camera_ids: list[str] = Field(min_length=1)
    re_download: bool = False



class StartSessionResponse(BaseModel):
    session_id: str
    course_id: str
    camera_ids: list[str]
    status: str


class SessionStatusResponse(BaseModel):
    session_id: str
    course_id: str
    camera_ids: list[str]
    status: str
    started_at: str | None = None
    error: str | None = None


class SessionAttendanceResponse(SessionStatusResponse):
    total_windows: int
    # student_id -> attendance percentage (0.0 to 100.0)
    attendance: dict[str, float]