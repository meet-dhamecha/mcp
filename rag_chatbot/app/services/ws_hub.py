"""
WebSocket Hub — manages all active connections and routes answers
back to the right client by request_id → session_id → connection.
"""

import asyncio
import json
from typing import Dict, Set, Optional
from datetime import datetime

from fastapi import WebSocket, WebSocketDisconnect
from loguru import logger

from app.models.schemas import WebSocketMessage, AnswerPayload, TaskStatus
from app.core.config import get_settings

settings = get_settings()


class ConnectionHub:
    def __init__(self):
        # session_id → WebSocket
        self._connections: Dict[str, WebSocket] = {}
        # request_id → session_id  (so we can route answers back)
        self._request_map: Dict[str, str] = {}
        # session_id → set of pending request_ids
        self._pending: Dict[str, Set[str]] = {}
        self._lock = asyncio.Lock()

    # ─────────────────────────────────────────────
    # Connection lifecycle
    # ─────────────────────────────────────────────

    async def connect(self, websocket: WebSocket, session_id: str) -> bool:
        if len(self._connections) >= settings.ws_max_connections:
            await websocket.close(code=1008, reason="Server at capacity")
            return False

        await websocket.accept()
        async with self._lock:
            self._connections[session_id] = websocket
            self._pending[session_id] = set()

        logger.info(f"[WS] Connected session={session_id}  total={len(self._connections)}")
        return True

    async def disconnect(self, session_id: str):
        async with self._lock:
            self._connections.pop(session_id, None)
            pending = self._pending.pop(session_id, set())
            # clean up request map
            for rid in pending:
                self._request_map.pop(rid, None)

        logger.info(f"[WS] Disconnected session={session_id}  total={len(self._connections)}")

    # ─────────────────────────────────────────────
    # Request registration
    # ─────────────────────────────────────────────

    async def register_request(self, request_id: str, session_id: str):
        async with self._lock:
            self._request_map[request_id] = session_id
            if session_id in self._pending:
                self._pending[session_id].add(request_id)

    # ─────────────────────────────────────────────
    # Push answer to client
    # ─────────────────────────────────────────────

    async def send_answer(self, answer: AnswerPayload):
        session_id = self._request_map.get(answer.request_id)
        if not session_id:
            logger.warning(f"[WS] No session for request_id={answer.request_id}")
            return

        ws = self._connections.get(session_id)
        if not ws:
            logger.warning(f"[WS] Session {session_id} disconnected before answer arrived")
            return

        msg = WebSocketMessage(
            type="answer",
            request_id=answer.request_id,
            payload=answer.model_dump(mode="json"),
        )
        try:
            await ws.send_text(msg.model_dump_json())
            # clean up after delivery
            async with self._lock:
                self._request_map.pop(answer.request_id, None)
                if session_id in self._pending:
                    self._pending[session_id].discard(answer.request_id)

            logger.info(
                f"[WS] Delivered request_id={answer.request_id} "
                f"latency={answer.latency_ms:.0f}ms cached={answer.from_cache}"
            )
        except Exception as e:
            logger.error(f"[WS] Failed to send answer: {e}")

    async def send_error(self, request_id: str, error: str, detail: str = ""):
        session_id = self._request_map.get(request_id)
        if not session_id:
            return
        ws = self._connections.get(session_id)
        if not ws:
            return

        msg = WebSocketMessage(
            type="error",
            request_id=request_id,
            payload={"error": error, "detail": detail},
        )
        try:
            await ws.send_text(msg.model_dump_json())
        except Exception as e:
            logger.error(f"[WS] send_error failed: {e}")

    async def send_status(self, request_id: str, status: str):
        session_id = self._request_map.get(request_id)
        if not session_id:
            return
        ws = self._connections.get(session_id)
        if not ws:
            return
        msg = WebSocketMessage(
            type="status",
            request_id=request_id,
            payload={"status": status},
        )
        try:
            await ws.send_text(msg.model_dump_json())
        except Exception:
            pass

    # ─────────────────────────────────────────────
    # Heartbeat loop
    # ─────────────────────────────────────────────

    async def heartbeat_loop(self, session_id: str, websocket: WebSocket):
        """Sends periodic pings to keep connection alive."""
        try:
            while True:
                await asyncio.sleep(settings.ws_heartbeat_interval)
                if session_id not in self._connections:
                    break
                ping = WebSocketMessage(type="ping", payload={"ts": datetime.utcnow().isoformat()})
                await websocket.send_text(ping.model_dump_json())
        except Exception:
            pass

    @property
    def stats(self) -> dict:
        return {
            "active_connections": len(self._connections),
            "pending_requests": len(self._request_map),
        }


# Singleton hub
hub = ConnectionHub()