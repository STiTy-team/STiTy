from collections import deque
from dataclasses import dataclass
import re

REPAIR_CUE_RE = re.compile(
    r"(아니[요야]?|말고|정정|죄송|실수|다시 말|wrong|actually|sorry|rather|i mean|wait,?\s*no|no,?\s+not|correction)",
    re.I,
)
STUTTER_DUP_RE = re.compile(r"\b(\w{1,12})(?:[,\s]+\1\b)+", re.I)
NUM_RE = re.compile(r"\d+(?:[.,]\d+)*")
DAYS_EN = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
DAYS_KO = {
    "월요일": "Monday", "화요일": "Tuesday", "수요일": "Wednesday",
    "목요일": "Thursday", "금요일": "Friday", "토요일": "Saturday", "일요일": "Sunday",
}
NEG_RE = re.compile(
    r"\b(no|not|never|don't|didn't|doesn't|won't|can't|cannot|isn't|aren't)\b|(안\s|못\s|없|아니|않)",
    re.I,
)
SPONTANEOUS_MT_NOTE = (
    "Speakers may pause, stutter, or self-repair. Preserve unfinished thoughts faithfully "
    "without inventing endings. When a speaker clearly corrects a number, day, name, or "
    "negation mid-turn, output the intended corrected meaning concisely."
)


class SpeakerPausePrior:
    def __init__(self, *, default_sec: float = 0.8, min_sec: float = 0.55, max_sec: float = 1.35, maxlen: int = 24):
        self.default_sec = float(default_sec)
        self.min_sec = float(min_sec)
        self.max_sec = float(max_sec)
        self._pauses: dict[str, deque[float]] = {}
        self._maxlen = max(4, int(maxlen))

    def observe(self, speaker_id: str, pause_sec: float) -> None:
        if not speaker_id or pause_sec <= 0.05 or pause_sec > 3.5:
            return
        q = self._pauses.get(speaker_id)
        if q is None:
            q = deque(maxlen=self._maxlen)
            self._pauses[speaker_id] = q
        q.append(float(pause_sec))

    def threshold(self, speaker_id: str) -> float:
        q = self._pauses.get(speaker_id)
        if not q or len(q) < 3:
            return self.default_sec
        vals = sorted(q)
        p75 = vals[int(0.75 * (len(vals) - 1))]
        return round(max(self.min_sec, min(self.max_sec, p75 * 1.25)), 3)


def has_stutter_repeat(text: str) -> bool:
    return bool(STUTTER_DUP_RE.search(text or ""))


def collapse_immediate_stutter(text: str) -> str:
    return STUTTER_DUP_RE.sub(r"\1", text or "")


@dataclass(frozen=True)
class SpokenFacts:
    numbers: frozenset[str]
    days: frozenset[str]
    negated: bool


@dataclass(frozen=True)
class SpokenEntry:
    seq: int
    audio_sec: float
    speaker_id: str
    source_text: str
    spoken_text: str
    facts: SpokenFacts


@dataclass(frozen=True)
class SpokenRepair:
    target_seq: int
    kind: str
    replaced: str
    corrected: str
    phrase: str


def extract_facts(text: str) -> SpokenFacts:
    s = text or ""
    low = s.lower()
    nums = frozenset(m.replace(",", "") for m in NUM_RE.findall(s))
    days = {d.capitalize() for d in DAYS_EN if re.search(rf"\b{d}\b", low)}
    for ko, en in DAYS_KO.items():
        if ko in s:
            days.add(en)
    return SpokenFacts(nums, frozenset(days), bool(NEG_RE.search(s)))


class SpokenTextLedger:
    def __init__(self, *, window_sec: float = 10.0, max_entries: int = 24):
        self.window_sec = float(window_sec)
        self._entries: deque[SpokenEntry] = deque(maxlen=max(4, int(max_entries)))
        self._seq = 0

    def record(self, audio_sec: float, speaker_id: str, source_text: str, spoken_text: str) -> SpokenEntry:
        self._seq += 1
        entry = SpokenEntry(
            seq=self._seq,
            audio_sec=float(audio_sec),
            speaker_id=speaker_id or "",
            source_text=source_text or "",
            spoken_text=spoken_text or "",
            facts=extract_facts(f"{source_text} {spoken_text}"),
        )
        self._entries.append(entry)
        return entry

    def check_repair(self, audio_sec: float, speaker_id: str, source_text: str, spoken_text: str) -> SpokenRepair | None:
        combined = f"{source_text or ''} {spoken_text or ''}"
        if not REPAIR_CUE_RE.search(combined) or not self._entries:
            return None
        new_facts = extract_facts(combined)
        cutoff = float(audio_sec) - self.window_sec
        for prev in reversed(self._entries):
            if prev.audio_sec < cutoff:
                break
            if speaker_id and prev.speaker_id and prev.speaker_id != speaker_id:
                continue
            if prev.facts.days and new_facts.days and prev.facts.days != new_facts.days:
                old_d = sorted(prev.facts.days)[0]
                new_d = sorted(new_facts.days - prev.facts.days or new_facts.days)[0]
                return SpokenRepair(prev.seq, "day", old_d, new_d, f"{new_d}, rather")
            if prev.facts.numbers and new_facts.numbers and prev.facts.numbers != new_facts.numbers:
                ordered_nums = [m.replace(",", "") for m in NUM_RE.findall(source_text or "")]
                final_num = ordered_nums[-1] if ordered_nums else sorted(new_facts.numbers)[-1]
                if final_num not in prev.facts.numbers:
                    old_num = sorted(prev.facts.numbers - new_facts.numbers or prev.facts.numbers)[0]
                    return SpokenRepair(prev.seq, "number", old_num, final_num, f"{final_num}, rather")
            if (
                prev.facts.negated != new_facts.negated
                and (prev.facts.days or prev.facts.numbers)
                and len((source_text or "").split()) <= 8
            ):
                label = "not" if new_facts.negated else "actually yes"
                return SpokenRepair(prev.seq, "negation", str(prev.facts.negated), str(new_facts.negated), f"{label}, rather")
        return None

    def clear(self) -> None:
        self._entries.clear()
        self._seq = 0
