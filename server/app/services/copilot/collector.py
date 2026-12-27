from core.components.registry import Transcribed, Translated

from app.models.conversation import ConversationEvent
from app.services.copilot.sidecar import CopilotTurn, MeetingCopilotSidecar


class CopilotCollector:
    def __init__(self) -> None:
        self._notes: dict[str, MeetingCopilotSidecar] = {}
        self._spoken: dict[str, list[str]] = {}

    def observe(self, event: ConversationEvent, lang: str) -> None:
        record = event.record
        if not isinstance(record, (Transcribed, Translated)):
            return
        translation = getattr(record, "translation", "").strip()
        if not record.original.strip():
            if translation:
                self._spoken.setdefault(lang, []).append(translation)
            return
        pieces = [*self._spoken.pop(lang, []), translation]
        self._notes.setdefault(lang, MeetingCopilotSidecar()).record_turn(
            CopilotTurn(
                segment_id=event.segment.number,
                speaker=record.speaker,
                language=record.language,
                target_lang=lang,
                original=record.original,
                translation=" ".join(piece for piece in pieces if piece),
                timestamp_sec=event.started_at,
                unclear=getattr(record, "unclear", False),
            )
        )

    def forget_line(self, lang: str) -> None:
        self._spoken.pop(lang, None)

    def notes(
        self, lang: str, *, topic: str = "", speaker_names: dict[str, str] | None = None
    ) -> MeetingCopilotSidecar:
        notes = self._notes.get(lang) or MeetingCopilotSidecar()
        notes.topic = topic.strip()
        notes.replace_speaker_names(speaker_names or {})
        return notes
