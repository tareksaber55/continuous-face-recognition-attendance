from fastapi import APIRouter
from helpers.config import get_settings


base_router = APIRouter(
    prefix='/api/v1'
)

app_settings = get_settings()
@base_router.get('/')
async def welcome():
    app_name = app_settings.APP_NAME
    app_version = app_settings.APP_VERSION
    return {
        'app_name':app_name,
        'app_version':app_version
    }