import asyncio
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Protocol

from fastapi import WebSocket, WebSocketDisconnect
from pydantic import TypeAdapter, ValidationError
from starlette.types import Message as Frame
from starlette.websockets import WebSocketState

from core.utils import logging
from core.utils.json import dumps

from app.api.schema import InvalidMessage
from app.utils.api import describe_validation_errors
from app.utils.errors import STiTyApiError, close_code_for

log = logging.getLogger(__name__)

NORMAL_CLOSE = 1000
WAITING_MESSAGES = 32


class OutgoingMessage(Protocol):
    def encode(self) -> dict: ...


class WebSocketConnectionHandler[IncomingMessage](ABC):
    def __init__(self, websocket: WebSocket, parser: TypeAdapter[IncomingMessage]):
        self.websocket = websocket
        self._parser = parser
        self._stopped = False
        self._arrived: asyncio.Queue = asyncio.Queue(WAITING_MESSAGES)
        self._sender: asyncio.Task
        self._cut_by: STiTyApiError | None = None

    @abstractmethod
    async def handle_connect(self) -> None: ...

    @abstractmethod
    async def handle_message(self, message: IncomingMessage | bytes) -> None: ...

    def answer_at_once(self, message: IncomingMessage | bytes) -> bool:
        """True for a message answered here, ahead of those still waiting to be handled."""
        return False

    @abstractmethod
    def produce_message(self) -> AsyncIterator[OutgoingMessage]: ...

    @abstractmethod
    async def handle_disconnect(self) -> None: ...

    async def run(self) -> None:
        await self.websocket.accept()
        try:
            await self.handle_connect()
        except Exception as e:
            await self._fail(e)
            return

        self._sender = asyncio.create_task(self._send_all())
        reader = asyncio.create_task(self._read_all())
        try:
            async for message in self._receive_all():
                await self.handle_message(message)
        except Exception as e:
            await self._fail(e)
        finally:
            reader.cancel()
            await self.handle_disconnect()
            await asyncio.gather(reader, self._sender, return_exceptions=True)
        if self._cut_by is not None:
            await self._close(self._cut_by.close_code, self._cut_by.code)
        await self._close(NORMAL_CLOSE)

    def stop(self) -> None:
        self._stopped = True

    def stop_sending(self) -> None:
        self._sender.cancel()

    def cut(self, reason: STiTyApiError) -> None:
        """Ends this connection from outside, dropping what it still had to handle and send."""
        self.stop()
        self._cut_by = reason
        self.stop_sending()
        while not self._arrived.empty():
            self._arrived.get_nowait()
        self._arrived.put_nowait(None)

    async def _receive_all(self) -> AsyncIterator[IncomingMessage | bytes]:
        while not self._stopped and (message := await self._arrived.get()) is not None:
            if isinstance(message, Exception):
                raise message
            if not self._stopped:
                yield message

    async def _read_all(self) -> None:
        try:
            while (frame := await self._receive_frame()) is not None:
                message = frame.get("bytes")
                if message is None:
                    message = self._parse(frame.get("text") or "")
                if message is not None and not self.answer_at_once(message):
                    await self._arrived.put(message)
            await self._arrived.put(None)
        except Exception as e:
            await self._arrived.put(e)

    async def _receive_frame(self) -> Frame | None:
        try:
            frame = await self.websocket.receive()
        except (WebSocketDisconnect, RuntimeError):
            return None
        return None if frame["type"] == "websocket.disconnect" else frame

    def _parse(self, text: str) -> IncomingMessage | None:
        try:
            return self._parser.validate_json(text)
        except ValidationError as e:
            field_errors = [error for error in e.errors() if error["loc"]]
            if not field_errors:
                log.debug("Ignored unknown message: %s", logging.said(text))
                return None
            raise InvalidMessage(describe_validation_errors(field_errors)) from e

    async def _send_all(self) -> None:
        try:
            async for message in self.produce_message():
                await self.websocket.send_text(dumps(message.encode()))
        except (WebSocketDisconnect, RuntimeError):
            log.debug("Stopped sending: client disconnected")
        except Exception as e:
            await self._fail(e)

    async def _fail(self, error: Exception) -> None:
        if isinstance(error, STiTyApiError):
            code, reason = error.close_code, error.code
        else:
            code, reason = close_code_for(500), "internal_error"
        log.error("Connection failed (%d %s): %s", code, reason, error, exc_info=error)
        await self._close(code, reason)

    async def _close(self, code: int, reason: str = "") -> None:
        if self.websocket.client_state != WebSocketState.CONNECTED:
            return
        try:
            await self.websocket.close(code, reason)
        except RuntimeError:
            pass
