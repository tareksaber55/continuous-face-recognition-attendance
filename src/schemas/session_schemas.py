from pydantic import BaseModel, Field



class StartSessionRequest(BaseModel):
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