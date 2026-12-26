from collections import deque
from dataclasses import dataclass
from difflib import SequenceMatcher
import math
import re

import numpy as np

NON_WORD_RE = re.compile(r"[^\w\s]")


def _norm_chars(text: str) -> str:
    return "".join(NON_WORD_RE.sub("", (text or "").lower()).split())


def _unit(vec: np.ndarray | None) -> np.ndarray | None:
    if vec is None:
        return None
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size == 0 or not np.isfinite(arr).all():
        return None
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-8 or not math.isfinite(norm):
        return None
    return arr / norm


class SystemVoiceRegistry:
    def __init__(self, *, max_voices: int = 12):
        self.max_voices = max(1, int(max_voices))
        self._vectors: dict[str, np.ndarray] = {}

    def enroll(self, voice_id: str, embedding: np.ndarray | None) -> bool:
        unit = _unit(embedding)
        if not voice_id or unit is None:
            return False
        if voice_id not in self._vectors and len(self._vectors) >= self.max_voices:
            self._vectors.pop(next(iter(self._vectors)))
        self._vectors[voice_id] = unit
        return True

    def max_similarity(self, embedding: np.ndarray | None) -> tuple[float, str]:
        unit = _unit(embedding)
        if unit is None or not self._vectors:
            return 0.0, ""
        best_sim = -1.0
        best_id = ""
        for vid, ref in self._vectors.items():
            sim = float(np.dot(ref, unit))
            if sim > best_sim:
                best_sim = sim
                best_id = vid
        return max(0.0, best_sim), best_id

    def clear(self) -> None:
        self._vectors.clear()


class TtsTextWindow:
    def __init__(self, *, window_sec: float = 8.0, max_items: int = 16):
        self.window_sec = float(window_sec)
        self._items: deque[tuple[float, str]] = deque(maxlen=max(1, int(max_items)))

    def record(self, text: str, now_sec: float) -> None:
        norm = _norm_chars(text)
        if norm:
            self._items.append((float(now_sec), norm))

    def overlap_score(self, asr_text: str, now_sec: float) -> float:
        hyp = _norm_chars(asr_text)
        if not hyp or not self._items:
            return 0.0
        cutoff = float(now_sec) - self.window_sec
        best = 0.0
        for ts, ref in self._items:
            if ts < cutoff:
                continue
            if hyp in ref and len(hyp) >= 3:
                return 1.0
            ratio = SequenceMatcher(None, hyp, ref, autojunk=False).ratio()
            if len(hyp) < len(ref) and len(hyp) >= 4:
                blocks = SequenceMatcher(None, hyp, ref, autojunk=False).get_matching_blocks()
                matched = sum(b.size for b in blocks)
                sub = matched / len(hyp)
                ratio = max(ratio, sub)
            if ratio > best:
                best = ratio
        return round(min(1.0, best), 4)

    def clear(self) -> None:
        self._items.clear()


@dataclass(frozen=True)
class EchoFusionDecision:
    suppress: bool
    barge_in: bool
    echo_score: float
    voice_sim: float
    text_overlap: float
    matched_voice: str
    reason: str


class ThreeClueEchoFusion:
    def __init__(
        self,
        *,
        voice_strong: float = 0.55,
        voice_weak: float = 0.40,
        text_strong: float = 0.65,
        text_weak: float = 0.45,
        echo_tail_sec: float = 0.8,
        window_sec: float = 8.0,
    ):
        self.voice_strong = float(voice_strong)
        self.voice_weak = float(voice_weak)
        self.text_strong = float(text_strong)
        self.text_weak = float(text_weak)
        self.echo_tail_sec = float(echo_tail_sec)
        self.voices = SystemVoiceRegistry()
        self.texts = TtsTextWindow(window_sec=window_sec)
        self._last_tts_end_sec = -999.0
        self._echo_rms_ema = 0.025

    def mark_tts_spoken(self, text: str, end_sec: float, voice_id: str = "", embedding: np.ndarray | None = None) -> None:
        self.texts.record(text, end_sec)
        self._last_tts_end_sec = max(self._last_tts_end_sec, float(end_sec))
        if voice_id and embedding is not None:
            self.voices.enroll(voice_id, embedding)

    def evaluate(
        self,
        *,
        now_sec: float,
        tts_active: bool,
        chunk_rms: float,
        speaker_embedding: np.ndarray | None = None,
        asr_text: str = "",
    ) -> EchoFusionDecision:
        in_tail = (float(now_sec) - self._last_tts_end_sec) <= self.echo_tail_sec
        clue_signal = bool(tts_active or in_tail)
        voice_sim, matched_voice = self.voices.max_similarity(speaker_embedding)
        text_ov = self.texts.overlap_score(asr_text, now_sec)

        voice_strong_hit = voice_sim >= self.voice_strong
        voice_weak_hit = voice_sim >= self.voice_weak
        text_strong_hit = text_ov >= self.text_strong
        text_weak_hit = text_ov >= self.text_weak

        if clue_signal and chunk_rms >= 0.015 and (voice_weak_hit or text_weak_hit or not asr_text):
            self._echo_rms_ema = max(0.015, min(0.09, 0.8 * self._echo_rms_ema + 0.2 * chunk_rms))

        barge_energy = chunk_rms >= max(0.06, self._echo_rms_ema * 2.1)

        s_sig = 0.35 if clue_signal else 0.0
        s_voice = 0.45 * min(1.0, max(0.0, (voice_sim - 0.20) / 0.50))
        s_text = 0.35 * text_ov if (clue_signal or voice_weak_hit) else 0.0
        echo_score = round(min(1.0, s_sig + s_voice + s_text), 4)

        if clue_signal and voice_weak_hit:
            return EchoFusionDecision(True, False, echo_score, round(voice_sim, 4), text_ov, matched_voice, "signal+voice")
        if clue_signal and text_strong_hit:
            return EchoFusionDecision(True, False, echo_score, round(voice_sim, 4), text_ov, matched_voice, "signal+text")
        if voice_strong_hit and text_weak_hit:
            return EchoFusionDecision(True, False, echo_score, round(voice_sim, 4), text_ov, matched_voice, "voice+text")
        if clue_signal and barge_energy and not voice_weak_hit and not text_weak_hit:
            return EchoFusionDecision(False, True, echo_score, round(voice_sim, 4), text_ov, matched_voice, "barge_in_human")
        if clue_signal and not barge_energy and chunk_rms < max(0.05, self._echo_rms_ema * 1.6):
            return EchoFusionDecision(True, False, echo_score, round(voice_sim, 4), text_ov, matched_voice, "signal_only")
        if tts_active and not voice_weak_hit and not text_weak_hit and chunk_rms >= 0.04:
            return EchoFusionDecision(False, True, echo_score, round(voice_sim, 4), text_ov, matched_voice, "barge_in_human")
        return EchoFusionDecision(False, False, echo_score, round(voice_sim, 4), text_ov, matched_voice, "clean_pass")

    def reset(self) -> None:
        self.voices.clear()
        self.texts.clear()
        self._last_tts_end_sec = -999.0
        self._echo_rms_ema = 0.025
