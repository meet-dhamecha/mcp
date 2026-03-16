"""
WebSocket endpoint + Redis pub/sub bridge.
───────────────────────────────────────────
Each session gets a WS connection. When a Celery task finishes it
publishes to Redis channel "answers:<session_id>". The listener
coroutine here picks that up and forwards it to the right WebSocket.
"""

import asyncio
import json
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from loguru import logger

import redis.asyncio as aioredis

from app.core.config import get_settings
from app.models.schemas import AnswerPayload, WebSocketMessage
from app.services.ws_hub import hub

settings = get_settings()
router = APIRouter()


@router.websocket("/ws/{session_id}")
async def websocket_endpoint(websocket: WebSocket, session_id: str):
    """
    Single WebSocket per user session.

    Protocol (JSON messages):
      Server → Client:
        { "type": "answer",  "request_id": "...", "payload": <AnswerPayload> }
        { "type": "status",  "request_id": "...", "payload": {"status": "..."} }
        { "type": "error",   "request_id": "...", "payload": {"error": "..."} }
        { "type": "ping",    "payload": {"ts": "..."} }

      Client → Server:
        { "type": "pong" }   (optional keepalive reply)
    """
    connected = await hub.connect(websocket, session_id)
    if not connected:
        return

    # Subscribe to this session's Redis answer channel
    pubsub_task = asyncio.create_task(
        _redis_listener(session_id)
    )
    heartbeat_task = asyncio.create_task(
        hub.heartbeat_loop(session_id, websocket)
    )

    try:
        while True:
            # Keep the connection alive; handle incoming client messages
            data = await websocket.receive_text()
            try:
                msg = json.loads(data)
                if msg.get("type") == "pong":
                    pass   # alive confirmation, no action needed
            except Exception:
                pass   # ignore malformed messages

    except WebSocketDisconnect:
        logger.info(f"[WS] Client disconnected session={session_id}")
    except Exception as e:
        logger.error(f"[WS] Error session={session_id}: {e}")
    finally:
        pubsub_task.cancel()
        heartbeat_task.cancel()
        await hub.disconnect(session_id)


async def _redis_listener(session_id: str):
    """
    Async Redis pub/sub listener — runs as a background task per WS connection.
    Celery workers publish to "answers:<session_id>"; we forward to the WS client.

    Message types:
      - JSON with type="answer"       → normal completed answer
      - JSON with type="stream_chunk" → streaming token from LLM
      - JSON with type="stream_end"   → streaming finished, includes full AnswerPayload
      - JSON with type="status"       → retry / processing status update
      - JSON with type="error"        → terminal error
    """
    channel = f"answers:{session_id}"
    redis = aioredis.from_url(settings.redis_url, decode_responses=True)
    pubsub = redis.pubsub()
    await pubsub.subscribe(channel)
    logger.debug(f"[Redis] Listening on {channel}")

    try:
        async for message in pubsub.listen():
            if message["type"] != "message":
                continue
            try:
                raw = json.loads(message["data"])
                msg_type = raw.get("type", "answer")

                if msg_type == "answer":
                    # Standard non-streaming answer
                    payload = AnswerPayload.model_validate(raw)
                    await hub.send_answer(payload)

                elif msg_type == "stream_chunk":
                    # Forward a raw chunk directly to the WebSocket
                    ws_msg = WebSocketMessage(
                        type="stream_chunk",
                        request_id=raw.get("request_id"),
                        payload={"chunk": raw.get("chunk", "")},
                    )
                    session_ws = hub._connections.get(session_id)
                    if session_ws:
                        await session_ws.send_text(ws_msg.model_dump_json())

                elif msg_type == "stream_end":
                    # Streaming complete — send the full payload
                    inner = raw.get("payload", {})
                    payload = AnswerPayload.model_validate(inner)
                    await hub.send_answer(payload)

                elif msg_type == "status":
                    # Retry / processing status notification
                    request_id = raw.get("request_id")
                    status_info = raw.get("payload", {})
                    if request_id:
                        await hub.send_status(request_id, status_info.get("status", "processing"))

                elif msg_type == "error":
                    payload = AnswerPayload.model_validate(raw)
                    await hub.send_answer(payload)

            except Exception as e:
                logger.error(f"[Redis] Failed to process message: {e}")
    except asyncio.CancelledError:
        pass
    finally:
        await pubsub.unsubscribe(channel)
        await redis.aclose()
        logger.debug(f"[Redis] Stopped listening on {channel}")