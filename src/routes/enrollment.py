import asyncio

import cv2
import json
import logging
import numpy as np

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from starlette.websockets import WebSocketState

from helpers.config import get_settings
from controllers.EnrollmentController import EnrollmentController
from controllers.exceptions import ControllerExceptions
from .enums.ResponseEnums import ResponseEnums

logger = logging.getLogger(__name__)

settings = get_settings()
REQUIRED_PHOTOS = settings.REQUIRED_PHOTOS
MAX_IMAGE_SIZE = settings.MAX_IMAGE_SIZE

enrollment_router = APIRouter(prefix="/api/v1")

@enrollment_router.websocket("/ws/enrollment")
async def enrollment_socket(websocket: WebSocket):
    await websocket.accept()

    # Access the application models through the WebSocket.
    app = websocket.app

    enroll_controller = EnrollmentController(
        detection_model=app.state.detection_model,
        alignment_model=app.state.alignment_model,
        embedding_model=app.state.embedding_model,
    )

    accepted_embeddings = []
    active = False

    try:
        while True:
            message = await websocket.receive()

            if message.get('type') == "websocket.disconnect":
                logger.info("Enrollment WebSocket disconnected")
                break

            if message.get("text") is not None:
                try:
                    data = json.loads(message["text"])
                except json.JSONDecodeError:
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
                        "required_photos": REQUIRED_PHOTOS,
                        "accepted_count": 0,
                    })

                elif action == "cancel":
                    accepted_embeddings.clear()
                    active = False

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
            if len(image_bytes) > MAX_IMAGE_SIZE:
                await websocket.send_json({
                    "type": ResponseEnums.PHOTO_REJECTED.value,
                    "reason": "Image is too large",
                    "accepted_count": len(accepted_embeddings),
                })
                continue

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

                accepted_embeddings.append(embedding)

            except ControllerExceptions.NoFaceDetectedError:
                await websocket.send_json({
                    "type": ResponseEnums.PHOTO_REJECTED.value,
                    "reason": "No face detected",
                    "accepted_count": len(accepted_embeddings),
                })
                continue

            except ControllerExceptions.LowQualityFaceError:
                await websocket.send_json({
                    "type": ResponseEnums.PHOTO_REJECTED.value,
                    "reason": "Face quality is too low",
                    "accepted_count": len(accepted_embeddings),
                })
                continue



            # Report accepted image
            accepted_count = len(accepted_embeddings)

            await websocket.send_json({
                "type": ResponseEnums.PHOTO_ACCEPTED.value,
                "accepted_count": accepted_count,
                "required_photos": REQUIRED_PHOTOS,
                "remaining": REQUIRED_PHOTOS - accepted_count,
            })

            # Complete enrollment
            if accepted_count >= REQUIRED_PHOTOS:
                
                avg_embedding = enroll_controller.average_embeddings(embeddings=accepted_embeddings)
                active = False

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