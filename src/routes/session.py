import logging

from fastapi import APIRouter, HTTPException, Request

from schemas.session_schemas import (
    StartSessionRequest,
    StartSessionResponse,
    SessionStatusResponse
)

logger = logging.getLogger(__name__)

session_router = APIRouter(prefix="/api/v1")

@session_router.post("/sessions/start")
async def start_session(data:StartSessionRequest,request:Request) -> StartSessionResponse:
    try:
        pass
    except:
        pass
    