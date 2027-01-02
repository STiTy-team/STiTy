import json
import re
import time
import zlib
from pathlib import Path
from unicodedata import normalize

import numpy as np

from .base import SynthesisResult, TtsBackend
from .spoken_text import spoken_text
from .voice_profile import (
    SpeakerAcousticProfile,
    blend_style_vectors,
    select_preset_weights,
)

DEFAULT_SUPERTONIC_DIR = Path.home() / ".cache/stity_models/tts/supertonic-3"
SUPERTONIC_REPO = "Supertone/supertonic-3"
SHIPPED_STEP = "onnx/vector_estimator.onnx"
SPLIT_STEP = "onnx/voice_step.onnx"
VOCODER_NCHWC = "onnx/vocoder_nchwc.onnx"
NO_TEXT = "onnx/no_text.npz"
SUPERTONIC_FILES = (
    "onnx/tts.json",
    "onnx/unicode_indexer.json",
    "onnx/duration_predictor.onnx",
    "onnx/text_encoder.onnx",
    SHIPPED_STEP,
    "onnx/vocoder.onnx",
    "voice_styles/F1.json",
)
AVAILABLE_LANGS = {
    "en", "ko", "ja", "ar", "bg", "cs", "da", "de", "el", "es", "et", "fi",
    "fr", "hi", "hr", "hu", "id", "it", "lt", "lv", "nl", "pl", "pt", "ro",
    "ru", "sk", "sl", "sv", "tr", "uk", "vi", "na",
}
EDGE_SILENCE_SEC = 1.0
SPEECH_MARGIN_SEC = 0.3
SHORTEST_SPEECH_SEC = 0.15
MALE_PRESETS = ["M1", "M2", "M3", "M4", "M5"]
FEMALE_PRESETS = ["F1", "F2", "F3", "F4", "F5"]
SURE_VOICED_SEC = 3.0
FULL_STEPS = 4
PLAIN_STEPS = 1
CFG_SCHEDULE = ("full", "reuse", "full", "reuse", "plain")
TEXT_PULL = 4.0

_EMOJI_RE = re.compile(
    "[\U0001f600-\U0001f64f\U0001f300-\U0001f5ff\U0001f680-\U0001f6ff"
    "\U0001f700-\U0001f77f\U0001f780-\U0001f7ff\U0001f800-\U0001f8ff"
    "\U0001f900-\U0001f9ff\U0001fa00-\U0001fa6f\U0001fa70-\U0001faff"
    "\u2600-\u26ff\u2700-\u27bf\U0001f1e6-\U0001f1ff]+",
    flags=re.UNICODE,
)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?。？！])\s+")
_REPL = {
    "–": "-", "‑": "-", "—": "-", "_": " ",
    "\u201c": '"', "\u201d": '"', "\u2018": "'", "\u2019": "'",
    "´": "'", "`": "'", "[": " ", "]": " ", "|": " ", "/": " ",
    "#": " ", "→": " ", "←": " ",
}
_END_PUNCT_RE = re.compile(r"[.!?;:,'\"')\]}…。」』】〉》›»]$")


def _chunk_text(text: str, max_len: int) -> list[str]:
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean:
        return []
    if len(clean) <= max_len:
        return [clean]
    parts = _SENT_SPLIT_RE.split(clean)
    chunks: list[str] = []
    cur = ""
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if not cur:
            cur = part
        elif len(cur) + 1 + len(part) <= max_len:
            cur = f"{cur} {part}"
        else:
            chunks.append(cur)
            cur = part
    if cur:
        chunks.append(cur)
    return chunks


def _clip_sec(predicted_sec: np.ndarray, speed: float) -> np.ndarray:
    speech_sec = np.maximum(predicted_sec - EDGE_SILENCE_SEC + SPEECH_MARGIN_SEC, SHORTEST_SPEECH_SEC)
    return EDGE_SILENCE_SEC + speech_sec / max(0.5, speed)


def _length_to_mask(lengths: np.ndarray, max_len: int | None = None) -> np.ndarray:
    upper = int(max_len if max_len is not None else lengths.max())
    ids = np.arange(0, upper)
    mask = (ids < np.expand_dims(lengths, axis=1)).astype(np.float32)
    return mask.reshape(-1, 1, upper)


class _UnicodeProcessor:
    def __init__(self, indexer_path: Path):
        self.indexer = json.loads(indexer_path.read_text())

    def preprocess(self, text: str, lang: str, *, unfinished: bool = False) -> str:
        code = (lang or "en").lower().split("-")[0]
        out = normalize("NFKD", spoken_text(text, code))
        out = _EMOJI_RE.sub("", out)
        for src, dst in _REPL.items():
            out = out.replace(src, dst)
        out = re.sub(r"[♥☆♡©\\]", "", out)
        out = out.replace("@", " at ").replace("e.g.,", "for example, ").replace("i.e.,", "that is, ")
        for p in (",", ".", "!", "?", ";", ":", "'"):
            out = out.replace(f" {p}", p)
        for dup in ('""', "''", "``"):
            while dup in out:
                out = out.replace(dup, dup[0])
        out = re.sub(r"\s+", " ", out).strip()
        if out and not _END_PUNCT_RE.search(out):
            out += "," if unfinished else "."
        if code not in AVAILABLE_LANGS:
            code = "na"
        return f"<{code}>{out}</{code}>"

    def encode(self, text: str, lang: str, *, unfinished: bool = False) -> tuple[np.ndarray, np.ndarray]:
        proc = self.preprocess(text, lang, unfinished=unfinished)
        vals = [ord(ch) for ch in proc]
        max_idx = len(self.indexer) - 1
        mapped = [self.indexer[v] if v <= max_idx and self.indexer[v] >= 0 else 0 for v in vals]
        ids = np.array([mapped], dtype=np.int64)
        lengths = np.array([len(mapped)], dtype=np.int64)
        return ids, _length_to_mask(lengths)


def _physical_pcores() -> list[int]:
    try:
        freqs: list[tuple[int, int]] = []
        cpu_root = Path("/sys/devices/system/cpu")
        for p in sorted(cpu_root.glob("cpu[0-9]*/cpufreq/cpuinfo_max_freq")):
            cpu_id = int(p.parent.parent.name[3:])
            freqs.append((cpu_id, int(p.read_text().strip())))
        if not freqs:
            return []
        top = max(f for _, f in freqs)
        fast = sorted(cid for cid, f in freqs if f >= int(top * 0.9))
        seen: set[tuple[int, ...]] = set()
        physical: list[int] = []
        for cid in fast:
            sib = cpu_root / f"cpu{cid}/topology/thread_siblings_list"
            key = (cid,)
            if sib.exists():
                raw = sib.read_text().strip()
                ids = []
                for part in raw.split(","):
                    if "-" in part:
                        lo, hi = map(int, part.split("-", 1))
                        ids.extend(range(lo, hi + 1))
                    else:
                        ids.append(int(part))
                key = tuple(sorted(ids))
            if key not in seen:
                seen.add(key)
                physical.append(cid)
        return physical
    except OSError:
        return []


def default_tts_threads() -> int:
    pcores = _physical_pcores()
    if pcores:
        return min(6, len(pcores))
    return 4


class SupertonicTts(TtsBackend):
    def __init__(
        self,
        model_dir: str | Path | None = None,
        *,
        num_threads: int = 0,
        default_voice: str = "F1",
        speed_scale: float = 1.05,
        silence_duration: float = 0.2,
    ):
        self.model_dir = Path(model_dir) if model_dir else DEFAULT_SUPERTONIC_DIR
        self.num_threads = max(1, int(num_threads)) if num_threads > 0 else default_tts_threads()
        self.default_voice = default_voice
        self.speed_scale = float(speed_scale)
        self.silence_duration = float(silence_duration)
        self._loaded = False
        self._styles: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.sample_rate = 44100
        self._base_chunk = 512
        self._compress = 6
        self._ldim = 24
        self._processor = None
        self._dp = None
        self._enc = None
        self._step = None
        self._without: dict[str, np.ndarray] = {}
        self._voc = None
        self._speaker_weights: dict[str, dict[str, float]] = {}
        self._chosen_from_sec: dict[str, float] = {}

    def load(self) -> None:
        if self._loaded:
            return
        import onnxruntime as ort

        onnx_dir = self.model_dir / "onnx"
        cfgs = json.loads((onnx_dir / "tts.json").read_text())
        self.sample_rate = int(cfgs["ae"]["sample_rate"])
        self._base_chunk = int(cfgs["ae"]["base_chunk_size"])
        self._compress = int(cfgs["ttl"]["chunk_compress_factor"])
        self._ldim = int(cfgs["ttl"]["latent_dim"])
        self._processor = _UnicodeProcessor(onnx_dir / "unicode_indexer.json")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.num_threads
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = True
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
        pcores = _physical_pcores()
        if len(pcores) >= self.num_threads > 1:
            opts.add_session_config_entry(
                "session.intra_op_thread_affinities",
                ";".join(str(c) for c in pcores[1 : self.num_threads]),
            )
        providers = ["CPUExecutionProvider"]
        self._dp = ort.InferenceSession(str(onnx_dir / "duration_predictor.onnx"), opts, providers=providers)
        self._enc = ort.InferenceSession(str(onnx_dir / "text_encoder.onnx"), opts, providers=providers)
        self._step = ort.InferenceSession(str(self.model_dir / SPLIT_STEP), opts, providers=providers)
        with np.load(self.model_dir / NO_TEXT) as values:
            self._without = dict(values)
        voc_path = self.model_dir / VOCODER_NCHWC
        if not voc_path.is_file():
            voc_path = onnx_dir / "vocoder.onnx"
        self._voc = ort.InferenceSession(str(voc_path), opts, providers=providers)

        style_dir = self.model_dir / "voice_styles"
        for p in sorted(style_dir.glob("*.json")):
            data = json.loads(p.read_text())
            ttl = np.array(data["style_ttl"]["data"], dtype=np.float32).reshape(data["style_ttl"]["dims"])
            dp = np.array(data["style_dp"]["data"], dtype=np.float32).reshape(data["style_dp"]["dims"])
            self._styles[p.stem] = (ttl, dp)
        self._loaded = True

    def clear_speakers(self, speaker_id: str = "") -> None:
        if speaker_id:
            self._speaker_weights.pop(speaker_id, None)
            self._chosen_from_sec.pop(speaker_id, None)
        else:
            self._speaker_weights.clear()
            self._chosen_from_sec.clear()

    def _was_a_guess(
        self, speaker_id: str, profile: SpeakerAcousticProfile, weights: dict[str, float]
    ) -> bool:
        """A voice chosen from a short sample is corrected once, when a longer one puts it in the other group."""
        if profile.voiced_sec < SURE_VOICED_SEC or self._chosen_from_sec.get(speaker_id, SURE_VOICED_SEC) >= SURE_VOICED_SEC:
            return False
        self._chosen_from_sec[speaker_id] = profile.voiced_sec
        sounds_female = profile.gender_score >= 0.0
        return sounds_female != (max(weights, key=weights.__getitem__) in FEMALE_PRESETS)

    def _taken_presets(self, speaker_id: str) -> set[str]:
        room = speaker_id.split("|", 1)[0] if "|" in speaker_id else ""
        taken: set[str] = set()
        for key, weights in self._speaker_weights.items():
            if key == speaker_id:
                continue
            key_room = key.split("|", 1)[0] if "|" in key else ""
            if key_room == room and weights:
                taken.add(max(weights, key=weights.__getitem__))
        return taken

    def _resolve_style(
        self,
        profile: SpeakerAcousticProfile | None,
        override_voice: str = "",
        speaker_id: str = "",
    ) -> tuple[np.ndarray, np.ndarray, str]:
        if override_voice and override_voice in self._styles:
            ttl, dp = self._styles[override_voice]
            return ttl, dp, override_voice
        if profile is not None and profile.voiced_sec >= 0.4:
            males = [v for v in MALE_PRESETS if v in self._styles]
            females = [v for v in FEMALE_PRESETS if v in self._styles]
            weights = self._speaker_weights.get(speaker_id) if speaker_id else None
            if weights and self._was_a_guess(speaker_id, profile, weights):
                weights = None
            if weights is None:
                taken = self._taken_presets(speaker_id) if speaker_id else set()
                weights = select_preset_weights(profile, males, females, taken=taken)
                if speaker_id and weights:
                    if len(self._speaker_weights) >= 64:
                        self._speaker_weights.pop(next(iter(self._speaker_weights)))
                    self._speaker_weights[speaker_id] = weights
                    self._chosen_from_sec[speaker_id] = profile.voiced_sec
            if weights:
                ttl, dp = blend_style_vectors(self._styles, weights)
                vid = "+".join(f"{k}:{w:.2f}" for k, w in weights.items())
                return ttl, dp, vid
        fallback = self.default_voice if self.default_voice in self._styles else next(iter(self._styles))
        ttl, dp = self._styles[fallback]
        return ttl, dp, fallback

    def _direction_step(
        self,
        noisy: np.ndarray,
        time_done: float,
        text: np.ndarray,
        style: np.ndarray,
        text_mask: np.ndarray,
        latent_mask: np.ndarray,
        mode: str,
        cached_uncond: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        t_arr = np.full((len(noisy), 1, 1), time_done, dtype=np.float32)
        cond = self._step.run(
            None,
            {
                "noisy": noisy,
                "latent_mask": latent_mask,
                "text_mask": text_mask,
                "time": t_arr,
                "text": text,
                "style_key": self._without["style_key"],
                "style_value": style,
            },
        )[0]
        if mode == "plain":
            return cond, cached_uncond
        if mode == "reuse" and cached_uncond is not None:
            return TEXT_PULL * cond - (TEXT_PULL - 1) * cached_uncond, cached_uncond
        uncond = self._step.run(
            None,
            {
                "noisy": noisy,
                "latent_mask": latent_mask,
                "text_mask": np.ones((len(noisy), 1, 1), dtype=np.float32),
                "time": t_arr,
                "text": self._without["no_text"],
                "style_key": self._without["no_style_key"],
                "style_value": self._without["no_style_value"],
            },
        )[0]
        return TEXT_PULL * cond - (TEXT_PULL - 1) * uncond, uncond

    def _direction(
        self,
        noisy: np.ndarray,
        time_done: float,
        text: np.ndarray,
        style: np.ndarray,
        text_mask: np.ndarray,
        latent_mask: np.ndarray,
        is_full: bool,
    ) -> np.ndarray:
        direction, _ = self._direction_step(
            noisy, time_done, text, style, text_mask, latent_mask, "full" if is_full else "plain"
        )
        return direction

    @staticmethod
    def _voice_seed(voice_id: str, seed: int | None) -> int:
        if seed is not None:
            return int(seed)
        return zlib.crc32((voice_id or "default").encode("utf-8")) & 0xFFFFFFFF

    def _infer_chunk(
        self,
        text: str,
        lang: str,
        ttl: np.ndarray,
        dp: np.ndarray,
        speed: float,
        *,
        unfinished: bool = False,
        seed: int = 0,
    ) -> np.ndarray:
        text_ids, text_mask = self._processor.encode(text, lang, unfinished=unfinished)
        dur = self._dp.run(None, {"text_ids": text_ids, "style_dp": dp, "text_mask": text_mask})[0]
        dur = _clip_sec(dur, speed)
        text_emb = self._enc.run(None, {"text_ids": text_ids, "style_ttl": ttl, "text_mask": text_mask})[0]
        wav_len_max = dur.max() * self.sample_rate
        wav_lengths = (dur * self.sample_rate).astype(np.int64)
        chunk_size = self._base_chunk * self._compress
        latent_len = int((wav_len_max + chunk_size - 1) // chunk_size)
        latent_dim = self._ldim * self._compress
        rng = np.random.default_rng(seed)
        xt = rng.standard_normal((1, latent_dim, latent_len), dtype=np.float32)
        latent_lengths = (wav_lengths + chunk_size - 1) // chunk_size
        latent_mask = _length_to_mask(latent_lengths, max_len=latent_len)
        xt = xt * latent_mask
        steps = len(CFG_SCHEDULE)
        cached_uncond = None
        for step, mode in enumerate(CFG_SCHEDULE):
            direction, cached_uncond = self._direction_step(
                xt, step / steps, text_emb, ttl, text_mask, latent_mask, mode, cached_uncond
            )
            xt = (xt + direction / steps) * latent_mask
        wav = self._voc.run(None, {"latent": xt})[0]
        return np.asarray(wav, dtype=np.float32).reshape(-1)

    def synthesize(
        self,
        text: str,
        *,
        lang: str = "en",
        speed: float = 1.0,
        profile: SpeakerAcousticProfile | None = None,
        speaker_id: str = "",
        override_voice: str = "",
        unfinished: bool = False,
        seed: int | None = None,
    ) -> SynthesisResult:
        self.load()
        t0 = time.perf_counter()
        code = (lang or "en").lower().split("-")[0]
        max_len = 120 if code in ("ko", "ja") else 260
        chunks = _chunk_text(text, max_len=max_len)
        if not chunks:
            return SynthesisResult(np.zeros(0, dtype=np.float32), self.sample_rate, 0.0, "", 0.0, 0.0)
        ttl, dp, voice_id = self._resolve_style(profile, override_voice, speaker_id)
        eff_speed = self.speed_scale * max(0.7, min(1.5, float(speed)))
        base_seed = self._voice_seed(voice_id, seed)
        parts = []
        sil = np.zeros(int(self.silence_duration * self.sample_rate), dtype=np.float32)
        for idx, ch in enumerate(chunks):
            if idx > 0 and sil.size > 0:
                parts.append(sil)
            parts.append(
                self._infer_chunk(
                    ch,
                    code,
                    ttl,
                    dp,
                    eff_speed,
                    unfinished=(unfinished and idx == len(chunks) - 1),
                    seed=base_seed,
                )
            )
        wav = np.concatenate(parts).astype(np.float32, copy=False)

        ms = (time.perf_counter() - t0) * 1000.0
        dur = float(wav.size / max(1, self.sample_rate))
        rtf = (ms / 1000.0) / max(dur, 1e-4)
        return SynthesisResult(wav, self.sample_rate, round(dur, 3), voice_id, round(rtf, 4), round(ms, 1))

    def close(self) -> None:
        self._dp = None
        self._enc = None
        self._step = None
        self._voc = None
        self._loaded = False
        self._speaker_weights.clear()
