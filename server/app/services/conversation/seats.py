import asyncio
import hashlib
import secrets
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from app.models.conversation import Conversation, Participant
from app.services.conversation.errors import ConversationError

if TYPE_CHECKING:
    from app.services.conversation.session import ConversationSession

TOKEN_BYTES = 32


@dataclass(eq=False)
class Seat:
    """One person's place in a room, which outlives the connection they first took it with."""

    key: str
    conversation: Conversation
    participant: Participant
    session: "ConversationSession | None"
    leaving: bool = False


class Seats:
    """Seats by the digest of their token; the token itself is only ever sent to its owner."""

    def __init__(self) -> None:
        self._seats: dict[str, Seat] = {}
        self._keys: dict[str, str] = {}
        self._refusals: dict[str, type[ConversationError]] = {}
        self._timers: dict[str, asyncio.TimerHandle] = {}

    def __len__(self) -> int:
        return len(self._seats) + len(self._refusals)

    def issue(
        self, conversation: Conversation, participant: Participant, session: "ConversationSession"
    ) -> tuple[Seat, str]:
        token = secrets.token_urlsafe(TOKEN_BYTES)
        seat = Seat(self._digest(token), conversation, participant, session)
        self._seats[seat.key] = seat
        self._keys[participant.id] = seat.key
        return seat, token

    def find(self, token: str) -> Seat | None:
        key = self._digest(token)
        refusal = self._refusals.get(key)
        if refusal is not None:
            raise refusal("this seat is gone")
        return self._seats.get(key)

    def has(self, seat: Seat) -> bool:
        return self._seats.get(seat.key) is seat

    def drop(self, participant: Participant) -> str | None:
        key = self._keys.pop(participant.id, None)
        if key is not None:
            del self._seats[key]
            self.keep(key)
        return key

    def refuse(self, participant: Participant, why: type[ConversationError], sec: float) -> None:
        """Tells whoever comes back within `sec` why the seat is gone."""
        key = self.drop(participant)
        if key is not None:
            self._refusals[key] = why
            self.after(sec, key, lambda: self._refusals.pop(key, None))

    def after(self, sec: float, key: str, action: Callable[[], object]) -> None:
        self.keep(key)
        self._timers[key] = asyncio.get_running_loop().call_later(sec, self._fire, key, action)

    def keep(self, key: str) -> None:
        timer = self._timers.pop(key, None)
        if timer is not None:
            timer.cancel()

    def _fire(self, key: str, action: Callable[[], object]) -> None:
        self._timers.pop(key, None)
        action()

    @staticmethod
    def _digest(token: str) -> str:
        return hashlib.sha256(token.encode()).hexdigest()
