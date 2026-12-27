from collections import Counter, deque
from dataclasses import asdict, dataclass
import re

ACTION_RE = re.compile(
    r"(할게요|드릴게요|하겠습니다|예약하|정리해서|보내드|잡아드|확인하겠|팔로우업|"
    r"\b(i'll|we'll|will send|will share|will book|will follow up|need to|action item|let's schedule|grab your number)\b)",
    re.I,
)
FACT_RE = re.compile(r"(\d{1,3}(?:,\d{3})+|\d+월\s*\d+일|\d+시|\d+명|\d+원|010-\d{3,4}-\d{4}|monday|tuesday|wednesday|thursday|friday|november\s+\d+|october\s+\d+)", re.I)


@dataclass(frozen=True)
class CopilotTurn:
    segment_id: int
    speaker: str
    language: str
    target_lang: str
    original: str
    translation: str
    timestamp_sec: float = 0.0
    unclear: bool = False


@dataclass(frozen=True)
class ActionItem:
    speaker: str
    original: str
    translation: str
    timestamp_sec: float
    cue: str


class MeetingCopilotSidecar:
    def __init__(self, *, max_turns: int = 500, topic: str = ""):
        self.topic = topic.strip()
        self._turns: deque[CopilotTurn] = deque(maxlen=max(10, int(max_turns)))
        self._speaker_names: dict[str, str] = {}
        self._actions: deque[ActionItem] = deque(maxlen=self._turns.maxlen)
        self._facts: list[str] = []
        self._seen_facts: set[str] = set()

    def set_speaker_name(self, speaker_id: str, display_name: str) -> None:
        raw = (speaker_id or "").strip()
        name = " ".join((display_name or "").split())[:48]
        if not raw:
            return
        if name:
            self._speaker_names[raw] = name
        else:
            self._speaker_names.pop(raw, None)

    def replace_speaker_names(self, names: dict[str, str]) -> None:
        self._speaker_names.clear()
        for speaker_id, display_name in names.items():
            self.set_speaker_name(speaker_id, display_name)

    def _display_speaker(self, speaker_id: str) -> str:
        raw = (speaker_id or "").strip()
        if not raw:
            return "Unknown"
        if raw in self._speaker_names:
            return self._speaker_names[raw]
        m = re.match(r"^speaker\s+(\d+)$", raw, re.I)
        return f"S{m.group(1)}" if m else raw

    def record_turn(self, turn: CopilotTurn) -> None:
        self._turns.append(turn)
        if turn.unclear:
            return
        combined = f"{turn.original} {turn.translation}".strip()
        match = ACTION_RE.search(combined)
        if match:
            self._actions.append(
                ActionItem(
                    speaker=turn.speaker,
                    original=turn.original.strip(),
                    translation=turn.translation.strip(),
                    timestamp_sec=turn.timestamp_sec,
                    cue=match.group(0),
                )
            )
        for fact_m in FACT_RE.findall(combined):
            token = fact_m if isinstance(fact_m, str) else fact_m[0]
            norm = token.strip()
            if norm and norm.lower() not in self._seen_facts and len(self._facts) < 40:
                self._seen_facts.add(norm.lower())
                self._facts.append(norm)

    def summary(self) -> dict:
        turns = list(self._turns)
        spk_counts = Counter(self._display_speaker(t.speaker) for t in turns)
        lang_counts = Counter((t.language or "unknown") for t in turns)
        highlights = [
            {"speaker": self._display_speaker(t.speaker), "original": t.original, "translation": t.translation}
            for t in turns[-6:]
            if not t.unclear and (t.translation.strip() or t.original.strip())
        ]
        return {
            "topic": self.topic,
            "turn_count": len(turns),
            "speakers": dict(spk_counts.most_common()),
            "languages": dict(lang_counts.most_common()),
            "key_facts": list(self._facts),
            "action_items": [
                {**asdict(a), "speaker": self._display_speaker(a.speaker)} for a in self._actions
            ],
            "recent_highlights": highlights,
        }

    def export_json(self) -> dict:
        return {
            "summary": self.summary(),
            "transcript": [
                {
                    **asdict(t),
                    "speaker_display": self._display_speaker(t.speaker),
                }
                for t in self._turns
            ],
        }

    def export_markdown(self) -> str:
        s = self.summary()
        suffix = f" — {s['topic']}" if s["topic"] else ""
        lines = [f"# Meeting Notes{suffix}", ""]
        lines.append(f"- Turns: {s['turn_count']}")
        lines.append(f"- Speakers: {', '.join(f'{k} ({v})' for k, v in s['speakers'].items()) or 'None'}")
        lines.append(f"- Languages: {', '.join(f'{k} ({v})' for k, v in s['languages'].items()) or 'None'}")
        if s["key_facts"]:
            lines.extend(["", "## Key Dates, Numbers & Facts", *[f"- {f}" for f in s["key_facts"]]])
        if s["action_items"]:
            lines.extend(["", "## Action Items"])
            for a in s["action_items"]:
                body = a["translation"] or a["original"]
                lines.append(f"- [ ] **{a['speaker']}**: {body} _(src: {a['original']})_")
        lines.extend(["", "## Bilingual Transcript"])
        for t in self._turns:
            tag = " _(unclear)_" if t.unclear else ""
            disp = self._display_speaker(t.speaker)
            lines.append(f"- **[{t.timestamp_sec:.1f}s] {disp} ({t.language})**{tag}: {t.original}")
            if t.translation and t.translation != t.original:
                lines.append(f"  - → {t.translation}")
        return "\n".join(lines) + "\n"
