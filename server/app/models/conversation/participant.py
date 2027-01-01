from collections import deque
from dataclasses import dataclass, field

from core.components.registry import Folded, Partial, Transcribed, Translated
from core.utils import langs

from app.models.conversation.events import (
    ConversationEvent,
    FinalOutput,
    FoldOutput,
    LanguagesChanged,
    PartialTranscript,
    ShowWaitingLines,
    TranslationLate,
)
from app.models.conversation.feed import Inbox


RESENT_LINES = 64


@dataclass(frozen=True)
class Languages:
    lang: str = ""
    target_lang: str = ""
    lang_map: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def reads(self) -> set[str]:
        mapped = (code for targets in self.lang_map.values() for code in targets)
        return {code for code in (self.lang, self.target_lang, *mapped) if code}

    def targets_for(self, language: str) -> tuple[str, ...]:
        return langs.pick_targets(
            language, lang=self.lang, target_lang=self.target_lang, lang_map=self.lang_map
        )


@dataclass
class Participant:
    id: str
    inbox: Inbox
    expects_translations: bool = True
    lang: str = ""
    target_lang: str = ""
    lang_map: dict[str, tuple[str, ...]] = field(default_factory=dict)
    channel: str | None = None
    number: int = 0
    can_speak: bool = True
    recording: bool = False
    takes_late_translations: bool = False
    device: dict | None = None
    speaker_names: dict[str, str] = field(default_factory=dict, repr=False)
    away: bool = False
    heard_at: float = float("-inf")
    audio_received: int = 0
    delivery: "Delivery" = field(init=False)
    _lines: deque[object] = field(
        default_factory=lambda: deque(maxlen=RESENT_LINES), init=False, repr=False
    )
    _lines_sent: int = field(default=0, init=False, repr=False)

    def __post_init__(self) -> None:
        self.delivery = Delivery(self)

    def set_languages(
        self,
        lang: str | None = None,
        target_lang: str | None = None,
        lang_map: object | None = None,
    ) -> None:
        new = self.after_change(lang, target_lang, lang_map)
        self.lang, self.target_lang, self.lang_map = new.lang, new.target_lang, new.lang_map

    def after_change(
        self, lang: str | None, target_lang: str | None, lang_map: object | None
    ) -> Languages:
        return Languages(
            langs.norm_code(lang) if lang else self.lang,
            langs.norm_code(target_lang) if target_lang else self.target_lang,
            self.lang_map if lang_map is None else langs.parse_map(lang_map),
        )

    def understands(self, lang: str, target_lang: str, lang_map: object | None) -> bool:
        return (
            (not lang or langs.norm_code(lang) == self.lang)
            and (not target_lang or langs.norm_code(target_lang) == self.target_lang)
            and (lang_map is None or langs.parse_map(lang_map) == self.lang_map)
        )

    def remember(self, events: list) -> None:
        for event in events:
            if isinstance(event, FinalOutput | FoldOutput):
                self._lines.append(event)
                self._lines_sent += 1

    def lines_after(self, received: int) -> list:
        missing = max(self._lines_sent - received, 0)
        return list(self._lines)[-missing:] if missing else []

    @property
    def speaks(self) -> list[str]:
        if self.lang_map:
            return list(self.lang_map)
        if not self.lang:
            return []
        return [code for code in (self.lang, self.target_lang) if code]

    @property
    def languages(self) -> Languages:
        return Languages(self.lang, self.target_lang, self.lang_map)

    @property
    def reads(self) -> set[str]:
        return self.languages.reads

    def targets_for(self, language: str) -> tuple[str, ...]:
        return self.languages.targets_for(language)


class Delivery:
    """Holds each line until its translation is there, so lines arrive in order.

    A client that takes late translations gets a line that waited too long as said, and its
    translation as a second `final` of the same segment. Any other client keeps waiting.

    New languages count from `LanguagesChanged` on: what was said before it keeps the old ones,
    and lines that wait for a language no longer read, late ones included, are shown as said.
    """

    def __init__(self, participant: Participant):
        self._participant = participant
        self._before_change: Languages | None = None
        self._queues: dict[str, deque[int]] = {}
        self._ready: dict[str, dict[int, ConversationEvent]] = {}
        self._lines: dict[str, dict[int, ConversationEvent]] = {}
        self._late: dict[str, dict[int, ConversationEvent]] = {}

    @property
    def _languages(self) -> Languages:
        return self._before_change or self._participant.languages

    def keep_languages(self) -> None:
        self._before_change = self._languages

    def accept(self, item: object) -> list:
        if isinstance(item, ShowWaitingLines):
            return self._show_waiting(list(self._queues))
        if isinstance(item, LanguagesChanged):
            gone = self._languages.reads - item.languages.reads
            self._before_change = item.languages
            return self._show_waiting([target for target in self._queues if target in gone])
        if not isinstance(item, ConversationEvent):
            return [item]
        record, number = item.record, item.segment.number
        if isinstance(record, Partial):
            target = getattr(record, "target_lang", "")
            if target and target not in self._languages.reads:
                return []
            return [PartialTranscript.of(item)]
        if isinstance(record, Transcribed):
            targets = (
                self._languages.targets_for(record.language)
                if self._participant.expects_translations
                else ()
            )
            if targets:
                for target in targets:
                    self._enqueue(target, number)
                    self._lines[target][number] = item
            else:
                self._enqueue("", number)
                self._ready[""][number] = item
            return self._flush()
        if isinstance(record, TranslationLate):
            return self._show_late(record.target_lang, number)
        if isinstance(record, Folded):
            if record.target_lang in self._languages.reads:
                return [FoldOutput.of(item)]
            return []
        if isinstance(record, Translated):
            if (
                not record.original.strip()
                and record.translation.strip()
                and record.commit_reason in ("lcp", "early")
                and record.target_lang in self._languages.reads
            ):
                return [FinalOutput.of(item)]
            if number in self._late.get(record.target_lang, ()):
                del self._late[record.target_lang][number]
                return [FinalOutput.of(item)] if record.original.strip() else []
            if number in self._queues.get(record.target_lang, ()):
                self._ready[record.target_lang][number] = item
                return self._flush()
            if (
                not self._participant.expects_translations
                and record.target_lang in self._languages.reads
            ):
                self._enqueue(record.target_lang, number)
                self._ready[record.target_lang][number] = item
                return self._flush()
        return []

    def _enqueue(self, target: str, number: int) -> None:
        self._queues.setdefault(target, deque()).append(number)
        self._ready.setdefault(target, {})
        self._lines.setdefault(target, {})
        self._late.setdefault(target, {})

    def _show_late(self, target: str, number: int) -> list:
        lines = self._lines.get(target, {})
        if not self._participant.takes_late_translations or number not in lines:
            return []
        out = []
        queue = self._queues[target]
        while queue and queue[0] <= number:
            waiting = queue.popleft()
            translated = self._ready[target].pop(waiting, None)
            line = lines.pop(waiting)
            if translated is not None:
                if translated.record.original.strip():
                    out.append(FinalOutput.of(translated))
            else:
                self._late[target][waiting] = line
                out.append(FinalOutput.untranslated(line, target, pending=True))
        return [*out, *self._flush()]

    def _show_waiting(self, targets: list[str]) -> list:
        out = []
        for target in targets:
            late = self._late[target]
            out += [FinalOutput.untranslated(late[n], target, pending=False) for n in sorted(late)]
            late.clear()
            queue = self._queues[target]
            while queue:
                number = queue.popleft()
                line = self._lines[target].pop(number, None)
                translated = self._ready[target].pop(number, None)
                if translated is not None and translated.record.original.strip():
                    out.append(FinalOutput.of(translated))
                elif line is not None:
                    out.append(FinalOutput.untranslated(line, target, pending=False))
        return out

    def _flush(self) -> list:
        out = []
        for target, queue in self._queues.items():
            ready = self._ready[target]
            while queue and queue[0] in ready:
                number = queue.popleft()
                event = ready.pop(number)
                self._lines[target].pop(number, None)
                if event.record.original.strip():
                    out.append(FinalOutput.of(event))
        return out
