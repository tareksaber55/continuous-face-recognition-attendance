import asyncio

import cv2
import json
import logging
import numpy as np

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from starlette.websockets import WebSocketState

from helpers.config import get_settings
from controllers.EnrollmentController import EnrollmentController
from exceptions import EnrollmentExceptions
from enums.ResponseEnums import ResponseEnums

logger = logging.getLogger(__name__)

settings = get_settings()

enrollment_router = APIRouter(prefix="/api/v1")

@enrollment_router.websocket("/ws/enrollment")
async def enrollment_socket(websocket: WebSocket):

    # Access the application models through the WebSocket.
    app = websocket.app

    enroll_controller = EnrollmentController(
        detection_model=app.state.detection_model,
        alignment_model=app.state.alignment_model,
        embedding_model=app.state.embedding_model,
        face_quality_model=app.state.face_quality_model
    )

    accepted_embeddings = []
    active = False

    
    session_start_time = None
    last_image_time = None
    semaphore = app.state.enrollment_semaphore
    try:
        await asyncio.wait_for(
            semaphore.acquire(),
            timeout=settings.ENROLLMENT_ACQUIRING_TIME_OUT,
        )
    except asyncio.TimeoutError:
        await websocket.close(
            code=1013,
            reason=ResponseEnums.SERVER_IS_BUSY.value,
        )
        return
    await websocket.accept()
    try:
        while True:                        
            now = asyncio.get_running_loop().time()
            if session_start_time is None:
                session_start_time = now

            # Maximum WebSocket lifetime
            if now - session_start_time >= settings.MAX_SESSION_DURATION:
                await websocket.send_json({
                    "type": ResponseEnums.ERROR.value,
                    "message": ResponseEnums.ENROLLMENT_SESSION_EXPIRED.value,
                })

                await websocket.close(code=1000)
                break
            
            
            try:
                message = await asyncio.wait_for(
                    websocket.receive(),
                    timeout=settings.MESSAGE_TIME_OUT,
                )

            except asyncio.TimeoutError:
                continue
            
            if message.get('type') == "websocket.disconnect":
                logger.info("Enrollment WebSocket disconnected")
                break

            if message.get("text") is not None:
                try:
                    data = json.loads(message["text"])
                    if not isinstance(data, dict):
                        raise ValueError("Expected a JSON object")

                except (json.JSONDecodeError, ValueError): 
                    await websocket.send_json({
                        "type": ResponseEnums.ERROR.value,
                        "message": ResponseEnums.INVALID_JSON.value,
                    })
                    continue

                action = data.get("action")

                if action == "start":
                    if active:
                        await websocket.send_json({
                            "type": ResponseEnums.ERROR.value,
                            "message": ResponseEnums.ENROLLMENT_ALREADY_ACTIVE.value,
                        })
                        continue

                    accepted_embeddings.clear()
                    active = True

                    await websocket.send_json({
                        "type": ResponseEnums.STARTED.value,
                        "required_photos": settings.REQUIRED_PHOTOS,
                        "accepted_count": 0,
                    })

                elif action == "cancel":
                    accepted_embeddings.clear()
                    active = False
                    last_image_time = None

                    await websocket.send_json({
                        "type": ResponseEnums.CANCELLED.value,
                    })

                else:
                    await websocket.send_json({
                        "type": ResponseEnums.ERROR.value,
                        "message": ResponseEnums.UNKNOWN_ACTION.value,
                    })

                continue

            # Handle binary messages (images)
            image_bytes = message.get("bytes")

            if image_bytes is None:
                continue

            if not active:
                await websocket.send_json({
                    "type": ResponseEnums.ERROR.value,
                    "message": ResponseEnums.START_ENROLLMENT_FIRST.value,
                })
                continue
            if len(image_bytes) > settings.MAX_IMAGE_SIZE:
                await websocket.send_json({
                    "type": ResponseEnums.PHOTO_REJECTED.value,
                    "reason": f"Image is too large, max image size is {settings.MAX_IMAGE_SIZE//1024*1024}MB",
                    "accepted_count": len(accepted_embeddings),
                })
                continue

            now = asyncio.get_running_loop().time()

            if (
                last_image_time is not None
                and now - last_image_time < settings.MIN_IMAGE_INTERVAL
            ):
                await websocket.send_json({
                    "type": ResponseEnums.PHOTO_REJECTED.value,
                    "reason": "Please wait before sending another image",
                    "accepted_count": len(accepted_embeddings),
                })
                continue

            last_image_time = now
            
            try:
                buffer = np.frombuffer(image_bytes, dtype=np.uint8)
                image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)

                if image is None or image.size == 0:
                    await websocket.send_json({
                        "type": ResponseEnums.PHOTO_REJECTED.value,
                        "reason": "Invalid image",
                        "accepted_count": len(accepted_embeddings),
                    })
                    continue

                embedding = await asyncio.to_thread(
                    enroll_controller.process_enrollment_image, image=image
                )


                if embedding.size == 0 or not np.all(np.isfinite(embedding)):
                    await websocket.send_json({
                    "type": ResponseEnums.PHOTO_REJECTED.value,
                    "reason": "error happened while processing",
                    "accepted_count": len(accepted_embeddings),
                    })
                    continue

                is_duplicate = False
                if accepted_embeddings:
                    similarities = np.dot(
                        np.asarray(accepted_embeddings),
                        embedding
                    )
                    logger.info(f'Similarity {list(similarities)}')

                    is_duplicate = np.any(
                        similarities >= settings.DUPLICATE_THRESHOLD
                    )
                if is_duplicate:
                    await websocket.send_json({
                        "type": ResponseEnums.PHOTO_REJECTED.value,
                        "reason": "Duplicate Image",
                        "accepted_count": len(accepted_embeddings),
                    })
                    continue

                accepted_embeddings.append(embedding)

            except EnrollmentExceptions.NoFaceDetectedError:
                await websocket.send_json({
                    "type": ResponseEnums.PHOTO_REJECTED.value,
                    "reason": "No face detected",
                    "accepted_count": len(accepted_embeddings),
                })
                continue

            except EnrollmentExceptions.LowQualityFaceError as e:
                await websocket.send_json({
                    "type": ResponseEnums.PHOTO_REJECTED.value,
                    "reason": f"{e.reasons}",
                    "accepted_count": len(accepted_embeddings),
                })
                continue

            except EnrollmentExceptions.MultipleFacesError:
                await websocket.send_json({
                    "type": ResponseEnums.PHOTO_REJECTED.value,
                    "reason": "the image has multiple faces, one face needed in the image",
                    "accepted_count": len(accepted_embeddings),
                })
                continue


            # Report accepted image
            accepted_count = len(accepted_embeddings)

            await websocket.send_json({
                "type": ResponseEnums.PHOTO_ACCEPTED.value,
                "accepted_count": accepted_count,
                "required_photos": settings.REQUIRED_PHOTOS,
                "remaining": settings.REQUIRED_PHOTOS - accepted_count,
            })

            # Complete enrollment
            if accepted_count >= settings.REQUIRED_PHOTOS:
                
                avg_embedding = enroll_controller.average_embeddings(embeddings=accepted_embeddings)

                await websocket.send_json({
                    "type": ResponseEnums.COMPLETED.value,
                    "accepted_count": accepted_count,
                    "embedding_dimension": int(avg_embedding.size),
                    "embedding": avg_embedding.tolist(),
                })
               
                await websocket.close(code=1000)
                break

    except WebSocketDisconnect:
        logger.info("Enrollment WebSocket disconnected")

    except Exception:
        logger.exception("Unexpected enrollment WebSocket error")

        if websocket.application_state == WebSocketState.CONNECTED:
            await websocket.send_json({
                "type": ResponseEnums.ERROR.value,
                "message": ResponseEnums.UNEXPECTED_ERROR.value,
            })
    finally:
        accepted_embeddings.clear()
        semaphore.release()