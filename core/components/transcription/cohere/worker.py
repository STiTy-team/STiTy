import argparse
import asyncio
import base64
import faulthandler
import gc
import json
import os
import re
import signal
import struct
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

try:
    from .speaker import MATCH_LIKENESS, CamPlusEmbedder, OnlineSpeakerTracker, logprob_margin
except ImportError:
    from speaker import MATCH_LIKENESS, CamPlusEmbedder, OnlineSpeakerTracker, logprob_margin

SR = 16000
ENCODER_FRAME_SAMPLES = 1280
MUTED_DBFS = -84.0
FLAT_SIGNAL_MEL_STD = 0.70
WORD_START = "▁"
MIN_FEATURE_FRAMES = 16
MAX_TOKENS_PER_SEC = 15
MIN_NEW_TOKENS = 16
MAX_LOOP_TOKENS = 24
MIN_LOOPED_TOKENS = 16
LOOP_REPEATS = 4
MAX_TOKENS_AFTER_LOOP = 4
LOOP_RESTART_SEC = 3.0
GAP_LIMITS = ((8, -0.5), (3, -0.25))
MIN_SCRIPT_SWITCH_CONFIDENCE = -0.25
UNSPACED = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]")
UNFINISHED = "\ufffd"
SENTENCE_END = re.compile(r"[.?!。？！]$")
KO_CLAUSE_CONNECTIVE = re.compile(r"(?:는데|니까|해서|지만|면서|다가|거나|고서)[.?!。？！]*$")
EARLY_SPEAK_SILENCE_SEC = 0.30
EOL_EDGE_MIN_WORDS = 3
DEFAULT_EOL_EDGE_MARGIN = 1.5
ANY_SPACED_LANGUAGE = "en"
HEADER = struct.Struct(">cI")
LATIN_LANGUAGES = frozenset({"de", "en", "es", "fr", "it", "nl", "pl", "pt", "vi"})
FATAL_CUDA_MARKERS = (
    "illegal memory access",
    "device-side assert",
    "unspecified launch failure",
    "context is destroyed",
    "illegal instruction",
)
GPU_HANG_TIMEOUT_SEC = 60


def is_fatal_cuda_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return any(marker in msg for marker in FATAL_CUDA_MARKERS)


def _run_with_hang_watchdog(fn, *args):
    faulthandler.dump_traceback_later(GPU_HANG_TIMEOUT_SEC, exit=True, file=sys.stderr)
    try:
        return fn(*args)
    finally:
        faulthandler.cancel_dump_traceback_later()


def said(text: str) -> str:
    return text if os.environ.get("STITY_LOG_SPEECH", "").strip() == "1" else f"<{len(text)} chars>"


def snap_grid(samples: int, floor: int = 0) -> int:
    snapped = (samples // ENCODER_FRAME_SAMPLES) * ENCODER_FRAME_SAMPLES
    if snapped < floor:
        snapped = ((floor + ENCODER_FRAME_SAMPLES - 1) // ENCODER_FRAME_SAMPLES) * ENCODER_FRAME_SAMPLES
    return snapped


def trailing_silence(x: np.ndarray, frame: float = 0.03, thr_db: float = 12.0) -> float:
    n = int(frame * SR)
    m = len(x) // n
    if m < 4:
        return 0.0
    energy = 10 * np.log10(np.mean(x[: m * n].reshape(m, n) ** 2, 1) + 1e-10)
    live = energy > MUTED_DBFS
    if not live.any():
        return 0.0
    speech = live & (energy > np.percentile(energy[live], 10) + thr_db)
    if speech.any():
        return (m - 1 - int(np.flatnonzero(speech)[-1])) * frame
    if not live[-1]:
        return (m - 1 - int(np.flatnonzero(live)[-1])) * frame
    return 0.0


def common_prefix(a: list, b: list) -> int:
    n = 0
    for x, y in zip(a, b):
        if x[1] != y[1]:
            break
        n += 1
    return n


def ends_near_loop(ids: list[int]) -> bool:
    return any(ends_in_loop(ids[: len(ids) - k]) for k in range(MAX_TOKENS_AFTER_LOOP + 1))


def ends_in_loop(ids: list[int]) -> bool:
    for size in range(2, MAX_LOOP_TOKENS + 1):
        span = max(size * LOOP_REPEATS, MIN_LOOPED_TOKENS)
        if len(ids) >= span and all(ids[-i] == ids[-i - size] for i in range(1, span - size + 1)):
            return True
    return False


def find_gaps(spans: list, first: int, min_gap: float) -> list[tuple[int, float, float]]:
    gaps = []
    for k in range(first, len(spans)):
        start = spans[k - 1][1] if k else 0.0
        if spans[k][0] - start >= min_gap:
            gaps.append((k, start, spans[k][0]))
    return gaps


def spoken_length(text: str) -> float:
    unspaced = len(UNSPACED.findall(text))
    return unspaced / 2 if unspaced else len(text.split())


def is_real_speech(text: str, confidence: float) -> bool:
    return any(spoken_length(text) >= words and confidence >= limit for words, limit in GAP_LIMITS)


def bare(text: str) -> str:
    return "".join(c for c in text.lower() if c.isalnum())


def echo_free(found: list[str], before: str, after: str) -> slice:
    start, end = 0, len(found)
    while start < end and bare(found[start]) == bare(before):
        start += 1
    while start < end and bare(found[end - 1]) == bare(after):
        end -= 1
    return slice(start, end)


def parts_unspaced(before: str, after: str) -> bool:
    if not before or not after or not after[0].isalnum():
        return False
    return bool(UNSPACED.match(after) or UNSPACED.match(before[-1]))


def sure_of_script(texts: list[str], scores: list[tuple[float, int]], before: str) -> int:
    for i, text in enumerate(texts):
        if UNSPACED.search(text) and not UNSPACED.search(texts[i - 1] if i else before):
            tokens = sum(n for _, n in scores[i:])
            if tokens and sum(s for s, _ in scores[i:]) / tokens < MIN_SCRIPT_SWITCH_CONFIDENCE:
                return i
    return len(texts)


def most_likely(logprobs: dict[str, float]) -> str:
    return max(logprobs, key=logprobs.get)


def choose_language(logprobs: dict[str, float], configured: list[str]) -> tuple[str, str | None]:
    heard = most_likely({lang: logprobs[lang] for lang in configured})
    return heard, None if most_likely(logprobs) in configured else heard


def tail_frames(frames: int, seconds: float, tail_sec: float) -> int:
    if tail_sec <= 0 or seconds <= tail_sec:
        return frames
    return max(1, round(frames * tail_sec / seconds))


def best_cut(spans, ends_word: list[bool], window_s: float, keep: float):
    best, best_gap = None, -1.0
    for k, (_, end) in enumerate(spans):
        if not ends_word[k]:
            continue
        if window_s - end < keep:
            break
        gap = (spans[k + 1][0] if k + 1 < len(spans) else end) - end
        if gap >= best_gap:
            best, best_gap = k, gap
    return None if best is None else (best, best_gap)


class CohereModel:
    def __init__(self, model_id: str, device: str | None, quant: str | None = None):
        import torch
        from transformers import AutoProcessor, CohereAsrV2ForConditionalGeneration
        from transformers.utils import cached_file

        self.torch = torch
        torch.set_num_threads(1)
        self.model_id = model_id
        self.quant = quant or "none"
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.tok = self.processor.tokenizer
        self.fast_engine = None
        if self.quant in ("fast_bf16", "fast_fp8") and self.device.startswith("cuda"):
            from fast_engine import build_fast_engine

            self.model, self.fast_engine = build_fast_engine(model_id, self.device, self.quant)
            self.fast_engine.init_fbank(self.processor.feature_extractor)
        elif self.quant in ("4bit", "8bit") and self.device.startswith("cuda"):
            from transformers import BitsAndBytesConfig

            skip = ["lm_head", "proj_out", "alignment_head"]
            if self.quant == "4bit":
                qc = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_use_double_quant=True,
                    llm_int8_skip_modules=skip,
                )
            else:
                qc = BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=skip)
            self.model = CohereAsrV2ForConditionalGeneration.from_pretrained(
                model_id, quantization_config=qc, device_map=self.device, dtype=torch.bfloat16
            ).eval()
        else:
            dtype = (
                torch.bfloat16
                if self.quant == "bf16" and self.device.startswith("cuda")
                else (torch.float16 if self.device.startswith("cuda") else torch.float32)
            )
            self.model = (
                CohereAsrV2ForConditionalGeneration.from_pretrained(model_id, dtype=dtype)
                .to(self.device)
                .eval()
            )
        gc.collect()
        if self.device.startswith("cuda"):
            torch.cuda.empty_cache()
        self._spk_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="spk-embed")
        self.special = set(self.tok.all_special_ids)
        self.eos = self.tok.eos_token_id
        self.model.generation_config.max_length = None
        slots = json.loads(Path(cached_file(model_id, "processor_config.json")).read_text())["prompt_slots"]
        self.known_languages = slots["language"]["values"]
        self.word_scores: list[tuple[float, int]] = []
        self.word_margins: list[float] = []
        self.beam2_words: list[str] = []
        self.latin_language = ""
        self.speaker = ""
        self.last_speaker_vec = None
        self.last_raw_lang = ""
        self.last_lang_margin = 0.0
        self._lang_token_ids = {lang: self.prompt(lang)[-1] for lang in self.known_languages}
        self._prompt_head = self.prompt(None)[:-1]

    def prompt(self, lang: str | None) -> list[int]:
        tokens = [
            WORD_START,
            "<|startofcontext|>",
            "<|startoftranscript|>",
            "<|pnc|>",
            "<|verbatim|>",
            f"<|{lang or 'unklang'}|>",
        ]
        return [self.tok.convert_tokens_to_ids(t) for t in tokens]

    def language_logprobs(self, encoded, mask, languages: list[str]) -> dict[str, float]:
        head = self.torch.tensor([self.prompt(None)[:-1]], device=self.device)
        logits = self.model(encoder_outputs=encoded, attention_mask=mask, decoder_input_ids=head).logits[0, -1]
        logprobs = self.torch.log_softmax(logits.float(), -1)
        return {lang: float(logprobs[self.prompt(lang)[-1]]) for lang in languages}

    def starts_word(self, token_id: int) -> bool:
        return self.tok.convert_ids_to_tokens(token_id).startswith(WORD_START)

    def words(self, ids: list[int]) -> list[tuple[str, list[int]]]:
        groups: list[list[int]] = []
        for i in ids:
            if i in self.special:
                continue
            if groups and not self.starts_word(i):
                groups[-1].append(i)
            else:
                groups.append([i])
        decoded = [(self.tok.decode(g).strip(), g) for g in groups]
        return [unit for text, ids in decoded if text for unit in self.split_unspaced(text, ids)]

    def split_unspaced(self, text: str, ids: list[int]) -> list[tuple[str, list[int]]]:
        if not UNSPACED.search(text):
            return [(text, ids)]
        units, letter = [("", [])], []
        for i in ids:
            letter.append(i)
            piece = self.tok.decode(letter).strip()
            if UNFINISHED in piece:
                continue
            if parts_unspaced(units[-1][0], piece):
                units.append((piece, letter))
            else:
                units[-1] = (units[-1][0] + piece, units[-1][1] + letter)
            letter = []
        units[-1] = (units[-1][0], units[-1][1] + letter)
        return units

    def score_words(self, out, ids: list[int], words: list[tuple[str, list[int]]]) -> list[tuple[float, int]]:
        beams = getattr(out, "beam_indices", None)
        logprobs = self.model.compute_transition_scores(
            out.sequences, out.scores, beams, normalize_logits=beams is None
        )[0].tolist()
        spoken = [(i, lp) for i, lp in zip(ids, logprobs) if i not in self.special]
        scores, at = [], 0
        for _, group in words:
            while [i for i, _ in spoken[at : at + len(group)]] != group:
                at += 1
            scores.append((sum(lp for _, lp in spoken[at : at + len(group)]), len(group)))
            at += len(group)
        return scores

    def hypothesis(self, audio: np.ndarray, prefix: list[int], want_alignment: bool, num_beams: int = 1):
        feats = self.processor.feature_extractor(
            audio, sampling_rate=SR, return_tensors="pt", return_attention_mask=True
        )
        if feats.input_features.shape[1] < MIN_FEATURE_FRAMES:
            return [], None
        mask = feats.attention_mask.to(self.device)
        max_new_tokens = int(len(audio) / SR * MAX_TOKENS_PER_SEC) + MIN_NEW_TOKENS
        output = (
            {"return_word_timestamp_logits": True}
            if want_alignment
            else {"return_dict_in_generate": True}
        )
        if num_beams > 1:
            output["num_beams"] = num_beams
        out = self.model.generate(
            input_features=feats.input_features.to(self.device, self.model.dtype),
            attention_mask=mask,
            decoder_input_ids=self.torch.tensor([prefix], device=self.device),
            do_sample=False,
            max_new_tokens=max_new_tokens,
            **output,
        )
        ids = out.sequences[0, len(prefix) :].tolist()
        if self.eos not in ids:
            print(
                f"[DEGENERATE] {len(ids)} tokens for {len(audio) / SR:.1f}s of audio without an end; "
                f"dropped: {said(self.tok.decode(ids[-24:]))!r}",
                file=sys.stderr,
                flush=True,
            )
            return [], None
        return self.words(ids), (out.alignment_logits, mask.cpu()) if want_alignment else None

    def score_tokens(self, ids: list[int], token_lps: list[float], words: list[tuple[str, list[int]]]) -> list[tuple[float, int]]:
        spoken = [(i, lp) for i, lp in zip(ids, token_lps) if i not in self.special]
        scores, at = [], 0
        for _, group in words:
            while [i for i, _ in spoken[at : at + len(group)]] != group:
                at += 1
            scores.append((sum(lp for _, lp in spoken[at : at + len(group)]), len(group)))
            at += len(group)
        return scores

    def margin_tokens(self, ids: list[int], token_margins: list[float], words: list[tuple[str, list[int]]]) -> list[float]:
        spoken = [(i, m) for i, m in zip(ids, token_margins) if i not in self.special]
        margins, at = [], 0
        for _, group in words:
            while [i for i, _ in spoken[at : at + len(group)]] != group:
                at += 1
            margins.append(min(m for _, m in spoken[at : at + len(group)]))
            at += len(group)
        return margins

    def _fast_hypothesis_in(
        self,
        audio: np.ndarray,
        languages: list[str],
        forced: list[int],
        want_alignment: bool,
        tail_sec: float = 0.0,
        num_beams: int = 1,
        draft: list[int] | None = None,
        verify_margin: float | None = None,
        verify_early_prev: list | None = None,
        speaker_tracker=None,
        speaker_lang_prior: float = 0.0,
        speaker_diarization: bool = False,
        speaker_learn: bool = False,
    ):
        self.speaker = ""
        self.last_speaker_vec = None
        self.last_raw_lang = ""
        self.last_lang_margin = 0.0
        spk_future = None
        if speaker_tracker is not None and (speaker_diarization or speaker_lang_prior > 0.0):
            tail_n = int(min(len(audio), max(tail_sec, 2.5) * SR))
            pool = getattr(self, "_spk_pool", None)
            if pool is not None:
                spk_future = pool.submit(speaker_tracker.embed_audio, audio[-tail_n:])
        if getattr(self.fast_engine, "_fbank_mel", None) is not None and len(audio) <= 30 * SR:
            features, mask = self.fast_engine.extract_features(audio)
            if features.shape[1] < MIN_FEATURE_FRAMES or (
                getattr(self.fast_engine, "last_fbank_std", FLAT_SIGNAL_MEL_STD) < FLAT_SIGNAL_MEL_STD
            ):
                if spk_future is not None:
                    spk_future.cancel()
                return [], None, None
        else:
            feats = self.processor.feature_extractor(
                audio, sampling_rate=SR, return_tensors="pt", return_attention_mask=True
            )
            if feats.input_features.shape[1] < MIN_FEATURE_FRAMES:
                if spk_future is not None:
                    spk_future.cancel()
                return [], None, None
            features = feats.input_features.to(self.device, self.fast_engine.dtype)
            mask = feats.attention_mask.to(self.device)
        frames, ck_list, cv_list, alignment = self.fast_engine.encode(features, mask, want_alignment)
        known = sorted(set(self.known_languages) | set(languages))
        for code in known:
            if code not in self._lang_token_ids:
                self._lang_token_ids[code] = self.prompt(code)[-1]
        lang_id_map = {code: self._lang_token_ids[code] for code in known}
        max_new = int(len(audio) / SR * MAX_TOKENS_PER_SEC) + MIN_NEW_TOKENS
        prefix_unk = self.prompt(None) + forced
        ids, tok_lps, tok_margins, ids2 = self.fast_engine.decode(
            prefix_unk, ck_list, cv_list, max_new, num_beams=num_beams, draft=draft,
            lang_pos=len(self._prompt_head) - 1,
        )
        lang_logits = getattr(self.fast_engine, "last_lang_logits", None)
        if lang_logits is not None:
            lp_full = self.torch.nn.functional.log_softmax(lang_logits.float(), dim=-1)
            codes = list(lang_id_map.keys())
            tids = [lang_id_map[c] for c in codes]
            raw_logprobs = dict(zip(codes, lp_full[tids].tolist()))
        else:
            raw_logprobs = self.fast_engine.language_logprobs(ck_list, cv_list, self._prompt_head, lang_id_map)
        spk_vec = None
        if spk_future is not None:
            spk_vec = spk_future.result()
        elif speaker_tracker is not None and (speaker_diarization or speaker_lang_prior > 0.0):
            tail_n = int(min(len(audio), max(tail_sec, 2.5) * SR))
            spk_vec = speaker_tracker.embed_audio(audio[-tail_n:])
        logprobs = (
            speaker_tracker.score_logprobs(spk_vec, raw_logprobs, speaker_lang_prior)[0]
            if (speaker_tracker is not None and speaker_lang_prior > 0.0)
            else raw_logprobs
        )
        lang, decode_as = choose_language(logprobs, languages)
        latin = {code: logprobs[code] for code in languages if code in LATIN_LANGUAGES}
        self.latin_language = most_likely(latin) if latin else ""
        keep = tail_frames(frames, len(audio) / SR, tail_sec)
        raw_for_learn = raw_logprobs
        if keep < frames:
            raw_tail_lp = self.fast_engine.language_logprobs(
                ck_list, cv_list, self._prompt_head, {code: self._lang_token_ids[code] for code in languages}, cross_slice=keep
            )
            raw_for_learn = raw_tail_lp
            tail_lp = (
                speaker_tracker.score_logprobs(spk_vec, raw_tail_lp, speaker_lang_prior)[0]
                if (speaker_tracker is not None and speaker_lang_prior > 0.0)
                else raw_tail_lp
            )
            lang = most_likely(tail_lp)
        if speaker_tracker is not None and (speaker_diarization or speaker_lang_prior > 0.0):
            raw_lang = most_likely({code: raw_for_learn[code] for code in languages if code in raw_for_learn})
            margin = logprob_margin(raw_for_learn, languages)
            self.last_speaker_vec = spk_vec
            self.last_raw_lang = raw_lang
            self.last_lang_margin = margin
            self.speaker = speaker_tracker.assign_vector(
                spk_vec, lang=raw_lang, lang_margin=margin, learn=speaker_learn
            )
        prefix = self.prompt(decode_as) + forced
        if decode_as is not None:
            ids, tok_lps, tok_margins, ids2 = self.fast_engine.decode(
                prefix, ck_list, cv_list, max_new, num_beams=num_beams, draft=draft
            )
        if self.eos not in ids:
            print(
                f"[DEGENERATE] {len(ids)} tokens for {len(audio) / SR:.1f}s of audio without an end; "
                f"dropped: {said(self.tok.decode(ids[-24:]))!r}",
                file=sys.stderr,
                flush=True,
            )
            return [], None, lang
        words = self.words(ids)
        margins = self.margin_tokens(ids, tok_margins, words)
        need_beam2 = bool(
            draft
            and not ids2
            and (
                (verify_margin is not None and self._might_sure_end(words, margins, verify_margin))
                or (verify_early_prev and self._might_early_end(words, verify_early_prev))
            )
        )
        if need_beam2:
            ids, tok_lps, tok_margins, ids2 = self.fast_engine.decode(
                prefix, ck_list, cv_list, max_new, num_beams=num_beams, draft=None
            )
            if self.eos not in ids:
                return [], None, lang
            words = self.words(ids)
            margins = self.margin_tokens(ids, tok_margins, words)
        self.word_scores = self.score_tokens(ids, tok_lps, words)
        self.word_margins = margins
        self.beam2_words = [w for w, _ in self.words(ids2)] if ids2 else []
        return words, (alignment, mask.cpu()) if want_alignment else None, lang

    @staticmethod
    def _might_sure_end(words: list, margins: list[float], threshold: float) -> bool:
        for end in range(len(words) - 1, 0, -1):
            if SENTENCE_END.search(words[end - 1][0]):
                seg = [text for text, _ in words[:end]]
                if not any(any(ch.isdigit() for ch in text) for text in seg) and min(margins[:end]) >= threshold:
                    return True
        return False

    @staticmethod
    def _might_early_end(words: list, prev: list) -> bool:
        cp = common_prefix(prev, words)
        for end in range(cp, 0, -1):
            if SENTENCE_END.search(words[end - 1][0]):
                seg = [text for text, _ in words[:end]]
                if not any(any(ch.isdigit() for ch in text) for text in seg):
                    return True
        return False

    def hypothesis_in(
        self,
        audio: np.ndarray,
        languages: list[str],
        forced: list[int],
        want_alignment: bool,
        tail_sec: float = 0.0,
        num_beams: int = 1,
        draft: list[int] | None = None,
        verify_margin: float | None = None,
        verify_early_prev: list | None = None,
        speaker_tracker=None,
        speaker_lang_prior: float = 0.0,
        speaker_diarization: bool = False,
        speaker_learn: bool = False,
    ):
        if self.fast_engine is not None:
            if num_beams not in (1, 2):
                raise ValueError(f"fast_engine supports num_beams in (1, 2), got {num_beams}")
            return self._fast_hypothesis_in(
                audio, languages, forced, want_alignment, tail_sec, num_beams,
                draft=draft, verify_margin=verify_margin, verify_early_prev=verify_early_prev,
                speaker_tracker=speaker_tracker,
                speaker_lang_prior=speaker_lang_prior,
                speaker_diarization=speaker_diarization,
                speaker_learn=speaker_learn,
            )
        from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import CohereAsrV2EncoderModelOutput

        feats = self.processor.feature_extractor(
            audio, sampling_rate=SR, return_tensors="pt", return_attention_mask=True
        )
        if feats.input_features.shape[1] < MIN_FEATURE_FRAMES:
            return [], None, None
        features = feats.input_features.to(self.device, self.model.dtype)
        mask = feats.attention_mask.to(self.device)
        with self.torch.no_grad():
            layers = [self.model.config.alignment_head_config.word_timestamp_layer + 1]
            encoded = self.model.model.encoder(
                features, attention_mask=mask, output_hidden_states=layers if want_alignment else None
            )
            alignment = self.model.get_word_timestamp_logits(encoded) if want_alignment else None
            encoded = CohereAsrV2EncoderModelOutput(
                last_hidden_state=encoded.last_hidden_state, attention_mask=encoded.attention_mask
            )
            known = sorted(set(self.known_languages) | set(languages))
            logprobs = self.language_logprobs(encoded, mask, known)
            lang, decode_as = choose_language(logprobs, languages)
            latin = {code: logprobs[code] for code in languages if code in LATIN_LANGUAGES}
            self.latin_language = most_likely(latin) if latin else ""
            frames = encoded.last_hidden_state.shape[1]
            keep = tail_frames(frames, len(audio) / SR, tail_sec)
            if keep < frames:
                tail = CohereAsrV2EncoderModelOutput(
                    last_hidden_state=encoded.last_hidden_state[:, -keep:],
                    attention_mask=encoded.attention_mask[:, -keep:],
                )
                lang = most_likely(self.language_logprobs(tail, mask, languages))
            prefix = self.prompt(decode_as) + forced
            gen_kwargs = {
                "attention_mask": mask,
                "encoder_outputs": encoded,
                "decoder_input_ids": self.torch.tensor([prefix], device=self.device),
                "do_sample": False,
                "max_new_tokens": int(len(audio) / SR * MAX_TOKENS_PER_SEC) + MIN_NEW_TOKENS,
                "return_dict_in_generate": True,
                "output_scores": True,
            }
            if num_beams > 1:
                gen_kwargs["num_beams"] = num_beams
            out = self.model.generate(**gen_kwargs)
        ids = out.sequences[0, len(prefix) :].tolist()
        if self.eos not in ids:
            print(
                f"[DEGENERATE] {len(ids)} tokens for {len(audio) / SR:.1f}s of audio without an end; "
                f"dropped: {said(self.tok.decode(ids[-24:]))!r}",
                file=sys.stderr,
                flush=True,
            )
            return [], None, lang
        words = self.words(ids)
        self.word_scores = self.score_words(out, ids, words)
        return words, (alignment, mask.cpu()) if want_alignment else None, lang

    def align(self, texts: list[str], alignment, lang: str | None):
        logits, mask = alignment
        logits.word_timestamp_logits = logits.word_timestamp_logits.float().cpu()
        try:
            chunks = self.processor.align_word_timestamps(
                " ".join(texts), logits, attention_mask=mask, language=lang
            )["chunks"]
        except (ValueError, RuntimeError, IndexError):
            return None
        return [tuple(c["timestamp"]) for c in chunks] if len(chunks) == len(texts) else None


class LocalAgreementStream:
    def __init__(
        self,
        model: CohereModel,
        lang: str | None,
        *,
        hop: float,
        poll: float,
        window: float,
        keep: float,
        agreement: int,
        endpoint_silence: float,
        languages: list[str] | None = None,
        language_tail: float = 0.0,
        num_beams: int = 1,
        escape_loops: bool = False,
        recover_gap: float = 0.0,
        sure_end: float | None = None,
        sure_end_margin: float | None = None,
        sure_mid_margin: float | None = None,
        eol_edge_sec: float = 0.0,
        speculative_decode: bool = False,
        early_speak: bool = False,
        speaker_diarization: bool = False,
        speaker_lang_prior: float = 0.0,
        speaker_match_threshold: float = MATCH_LIKENESS,
        speaker_tracker=None,
        overlap_detection: bool = False,
        overlap_detector=None,
        overlap_recovery: bool = False,
        overlap_separator=None,
        overlap_recovery_threshold: float = 0.45,
        overlap_min_sec: float = 0.6,
        overlap_min_confidence: float = -0.15,
    ):
        self.model, self.lang = model, lang
        self.escape_loops = escape_loops
        self.recover_gap = recover_gap
        self.sure_end = sure_end
        self.sure_end_margin = sure_end_margin
        self.sure_mid_margin = sure_mid_margin
        self.eol_edge_sec = max(0.0, float(eol_edge_sec or 0.0))
        self.speculative_decode = speculative_decode
        self.early_speak = early_speak
        self.speaker_diarization = bool(speaker_diarization)
        self.speaker_lang_prior = max(0.0, float(speaker_lang_prior or 0.0))
        self.speaker_match_threshold = float(MATCH_LIKENESS if speaker_match_threshold is None else speaker_match_threshold)
        self.speaker_tracker = speaker_tracker
        self.overlap_detection = bool(overlap_detection or overlap_recovery)
        self.overlap_detector = overlap_detector
        self.overlap_recovery = bool(overlap_recovery)
        self.overlap_separator = overlap_separator
        self.overlap_recovery_threshold = float(overlap_recovery_threshold)
        self.overlap_min_sec = max(0.3, float(overlap_min_sec))
        self.overlap_min_confidence = float(overlap_min_confidence)
        self.overlap = False
        self.overlap_prob = 0.0
        self._ov_start: int | None = None
        self._ov_end: int = 0
        self._ov_last_end: int = 0
        self._ov_quiet_hops: int = 0
        self._ov_primary_from: int = 0
        self._recent_secondary: list[str] = []
        self._secondary_queue: list[dict] = []
        self.speaker = ""
        self._last_spk_learn_len = 0
        self.languages = languages or []
        self.language_tail = language_tail
        self.num_beams = max(1, int(num_beams))
        self.hop, self.poll = int(hop * SR), int(poll * SR)
        self.window, self.keep = window, keep
        self.agreement, self.endpoint_silence = agreement, endpoint_silence
        self.hard_window = min(window + 10.0, 34.0)
        self.prompt = model.prompt(lang)
        self.audio = np.zeros(0, np.float32)
        self.offset = 0
        self.decoded = 0
        self.last_step = 0
        self.cut = 0
        self.final: list = []
        self.final_scores: list[tuple[float, int]] = []
        self.final_spans: list[tuple[float, float] | None] = []
        self.reported = 0
        self.latin_language = ""
        self.in_window: list = []
        self.history: list = []
        self.partial: list = []
        self.step_count = 0
        self._empty_streak = 0
        self.ready_end_text = ""
        self.ready_end_eol_text = ""

    @property
    def received(self) -> int:
        return self.offset + len(self.audio)

    def feed(self, pcm: np.ndarray) -> str:
        before = self.final_text()
        self.audio = np.concatenate([self.audio, pcm])
        while self.received - self.decoded >= self.poll:
            self._tick(self.decoded + self.poll)
        return self.final_text()[len(before) :]

    def feed_whole(self, pcm: np.ndarray) -> str:
        before = self.final_text()
        if pcm.size:
            self.audio = np.concatenate([self.audio, pcm])
        win_samples = int(self.window * SR)
        while self.received - self.cut > win_samples:
            chunk_end = self.cut + win_samples
            prev_cut = self.cut
            self._step(chunk_end, last=False)
            if self.cut <= prev_cut:
                self._hard_cut(chunk_end)
        if self.received > self.cut or self.partial:
            self._step(self.received, last=True)
        self.decoded = self.received
        self.last_step = self.received
        self._drop_read_audio()
        return self.final_text()[len(before) :]

    def close(self) -> str:
        before = self.final_text()
        if self.received > self.decoded or self.partial:
            self._step(self.received, last=True)
        return self.final_text()[len(before) :]

    def final_text(self) -> str:
        return self._join(self.final)

    def partial_text(self) -> str:
        return self._join(self.final + self.partial)[len(self.final_text()) :]

    def _join(self, units) -> str:
        return " ".join(w for w in self._merge(units) if w)

    def _continues(self, ids: list[int]) -> bool:
        return bool(ids) and not self.model.starts_word(ids[0])

    def _word_groups(self, units, by_letter: bool = False) -> list[list[int]]:
        groups: list[list[int]] = []
        for i, (text, ids) in enumerate(units):
            splits = by_letter and i and parts_unspaced(units[i - 1][0], text)
            if groups and self._continues(ids) and not splits:
                groups[-1].append(i)
            else:
                groups.append([i])
        return groups

    def _merge(self, units) -> list[str]:
        return ["".join(units[i][0] for i in g) for g in self._word_groups(units)]

    def _window(self, t: int) -> np.ndarray:
        return self.audio[self.cut - self.offset : t - self.offset]

    def _tick(self, t: int) -> None:
        due = t - self.last_step >= self.hop
        if due or (self.partial and self._at_endpoint(self._window(t))):
            self.last_step = t
            self._step(t, last=False)
        self.decoded = t
        self._drop_read_audio()

    def _step(self, t: int, last: bool) -> None:
        self.step_count += 1
        self.ready_end_text = ""
        self.ready_end_eol_text = ""
        if (t - self.cut) / SR > self.hard_window:
            self._hard_cut(t)
        window = self._window(t)
        window_s = len(window) / SR
        need_trim = window_s > self.window
        forced = [i for _, ids in self.in_window for i in ids]
        draft = self._spec_draft()
        want_align = need_trim or self.recover_gap > 0 or self.eol_edge_sec > 0
        words, alignment = self._hypothesis(window, forced, want_align, draft=draft)
        if self.escape_loops and ends_near_loop(forced + [i for _, ids in words for i in ids]):
            self._restart(t)
            return
        ends = last or self._at_endpoint(window)
        if not ends and not words and self.partial:
            self._empty_streak += 1
            if self._empty_streak == 1:
                return
        else:
            self._empty_streak = 0
        n = len(words) if ends else self._agreed(words)
        scores = self._scores(words)
        if not ends and self.sure_end is not None:
            n = max(n, self._surely_ended(words, scores))
        if not ends and self.sure_end_margin is not None:
            n = max(n, self._surely_ended_by_margin(words))
        if not ends and self.sure_mid_margin is not None:
            n = max(n, self._surely_mid_by_margin(words))
        cached_spans = None
        if not ends and self.eol_edge_sec > 0:
            eol_n, cached_spans = self._surely_eol_by_edge(words, alignment, window_s)
            n = max(n, eol_n)
        if not ends and self.early_speak:
            ready_end, ready_eol = self._ready_early_end(words, n, window)
            if ready_end > n:
                base_len = len(self._join(self.final + words[:n]))
                self.ready_end_text = self._join(self.final + words[:ready_end])[base_len:].strip()
            if ready_eol > n:
                base_len = len(self._join(self.final + words[:n]))
                self.ready_end_eol_text = self._join(self.final + words[:ready_eol])[base_len:].strip()
        scores = scores[:n]
        if not ends:
            before = self.final[-1][0] if self.final else ""
            n = sure_of_script([text for text, _ in words[:n]], scores, before)
        confirmed, scores, spans = words[:n], scores[:n], [None] * n
        if self.recover_gap > 0 and n and alignment is not None:
            confirmed, scores, spans = self._fill_gaps(window, words, n, scores, alignment, cached_spans)
        self._add_final(confirmed, scores, spans)
        self.in_window += confirmed
        if self.overlap_detection and self.overlap_detector is not None and (confirmed or self.overlap_recovery):
            ov_win = window[-int(3.0 * SR) :] if len(window) > int(3.0 * SR) else window
            ov = self.overlap_detector.detect(ov_win)
            self.overlap = ov.overlap
            self.overlap_prob = ov.overlap_prob
        else:
            self.overlap = False
            self.overlap_prob = 0.0
        if self.overlap_recovery and self.overlap_separator is not None and self.languages:
            try:
                self._track_overlap(t, last)
            except Exception as e:
                print(f"[OVERLAP-ERR] {type(e).__name__}: {e}", file=sys.stderr, flush=True)
                self._ov_start = None
        if (
            confirmed
            and self.speaker_tracker is not None
            and (self.speaker_diarization or self.speaker_lang_prior > 0.0)
            and len(self.final) > self._last_spk_learn_len
        ):
            vec = getattr(self.model, "last_speaker_vec", None)
            raw_lang = getattr(self.model, "last_raw_lang", "")
            margin = float(getattr(self.model, "last_lang_margin", 0.0) or 0.0)
            assigned = self.speaker_tracker.assign_vector(
                vec, lang=raw_lang, lang_margin=margin, learn=not self.overlap
            )
            if assigned:
                self.speaker = assigned
            self._last_spk_learn_len = len(self.final)
        self.partial = words[n:]
        self.history = [h[n:] for h in self.history if common_prefix(h, words) >= n]
        if need_trim and not last and alignment is not None:
            self._trim(alignment, t, window_s)

    def _spec_draft(self) -> list[int] | None:
        if not self.speculative_decode or not self.partial:
            return None
        if self.sure_end_margin is not None and any(SENTENCE_END.search(w) for w, _ in self.partial[:-1]):
            return None
        return [i for _, ids in self.partial for i in ids]

    def _hypothesis(self, audio: np.ndarray, forced: list[int], want_alignment: bool, draft: list[int] | None = None):
        if not self.languages:
            return self.model.hypothesis(audio, self.prompt + forced, want_alignment, self.num_beams)
        spk_kw = (
            {
                "speaker_tracker": self.speaker_tracker,
                "speaker_lang_prior": self.speaker_lang_prior,
                "speaker_diarization": self.speaker_diarization,
                "speaker_learn": False,
            }
            if getattr(self, "speaker_tracker", None) is not None
            and (getattr(self, "speaker_diarization", False) or getattr(self, "speaker_lang_prior", 0.0) > 0.0)
            else {}
        )
        if draft:
            verify = self.sure_end_margin if len(self.history) >= 1 else None
            need_prev = getattr(self, "early_speak", False) or getattr(self, "eol_edge_sec", 0.0) > 0
            prev = self.history[-1] if (need_prev and self.history) else None
            words, alignment, lang = self.model.hypothesis_in(
                audio, self.languages, forced, want_alignment, self.language_tail, self.num_beams,
                draft=draft, verify_margin=verify, verify_early_prev=prev, **spk_kw,
            )
        else:
            words, alignment, lang = self.model.hypothesis_in(
                audio, self.languages, forced, want_alignment, self.language_tail, self.num_beams, **spk_kw,
            )
        self.lang = lang or self.lang
        self.latin_language = self.model.latin_language
        heard_speaker = getattr(self.model, "speaker", "")
        if heard_speaker:
            self.speaker = heard_speaker
        return words, alignment

    def _fill_gaps(
        self, window: np.ndarray, words: list, n: int, scores: list, alignment, spans=None
    ) -> tuple[list, list, list]:
        known = len(self.in_window)
        if spans is None:
            spans = self._spans(alignment, self.in_window + words)
        if spans is None:
            return words[:n], scores, [None] * n
        gaps = {k - known: (start, end) for k, start, end in find_gaps(spans[: known + n], known, self.recover_gap)}
        voice = getattr(self.model, "last_speaker_vec", None)
        latin, filled, filled_scores, filled_spans = self.latin_language, [], [], []
        for k, word in enumerate(words[:n]):
            if k in gaps:
                start, end = gaps[k]
                found, found_scores = self._decode_gap(window[int(start * SR) : int(end * SR)])
                before = (self.in_window + filled)[-1:]
                kept = echo_free([text for text, _ in found], before[0][0] if before else "", word[0])
                filled += found[kept]
                filled_scores += found_scores[kept]
                filled_spans += [gaps[k]] * len(found[kept])
            filled.append(word)
            filled_scores.append(scores[k])
            filled_spans.append(spans[known + k])
        self.latin_language, self.model.last_speaker_vec = latin, voice
        return filled, filled_scores, filled_spans

    def _add_final(self, words: list, scores: list, spans: list | None = None) -> None:
        began = self.cut / SR
        self.final += words
        self.final_scores += scores
        self.final_spans += [span and (began + span[0], began + span[1]) for span in spans or [None] * len(words)]

    def _decode_gap(self, audio: np.ndarray) -> tuple[list, list]:
        words, _, lang = self.model.hypothesis_in(audio, self.languages, [], False, 0.0, self.num_beams)
        scores = self.model.word_scores if words else []
        tokens = sum(n for _, n in scores)
        confidence = sum(s for s, _ in scores) / tokens if tokens else 0.0
        sure = is_real_speech(self._join(words), confidence) and not ends_in_loop([i for _, ids in words for i in ids])
        print(
            f"[GAP] {len(audio) / SR:.1f}s {lang} {confidence:.2f} {'kept' if sure else 'dropped'}: {said(self._join(words))}",
            file=sys.stderr,
            flush=True,
        )
        return (words, scores) if sure else ([], [])

    def _scores(self, words: list) -> list[tuple[float, int]]:
        return self.model.word_scores if self.languages and words else [(0.0, 0)] * len(words)

    def new_words(self) -> dict[str, list]:
        new = range(self.reported, len(self.final))
        self.reported = len(self.final)
        scores: list[tuple[float, int]] = []
        spans: list[tuple[float, float] | None] = []
        for i in new:
            (logprob, tokens), span = self.final_scores[i], self.final_spans[i]
            if scores and self._continues(self.final[i][1]):
                before, began = scores.pop(), spans.pop()
                logprob, tokens = logprob + before[0], tokens + before[1]
                span = (began[0], span[1]) if began and span else began or span
            scores.append((logprob, tokens))
            spans.append(span and (round(span[0], 2), round(span[1], 2)))
        return {"scores": scores, "spans": spans}

    def _at_endpoint(self, window: np.ndarray) -> bool:
        return self.endpoint_silence > 0 and trailing_silence(window) >= self.endpoint_silence

    def _agreed(self, words) -> int:
        self.history = (self.history + [words])[-self.agreement :]
        if len(self.history) < self.agreement:
            return 0
        n = min(common_prefix(self.history[0], h) for h in self.history[1:])
        identical = all(h == words for h in self.history)
        if n and any(len(h) <= n for h in self.history) and not identical:
            n -= 1
        return n

    def _surely_ended(self, words: list, scores: list) -> int:
        if len(self.history) < 2:
            return 0
        for end in range(min(common_prefix(self.history[-2], words), len(words) - 1), 0, -1):
            if SENTENCE_END.search(words[end - 1][0]) and not self._continues(words[end][1]):
                tokens = sum(count for _, count in scores[:end])
                if tokens and sum(logprob for logprob, _ in scores[:end]) / tokens >= self.sure_end:
                    return end
        return 0

    def _surely_ended_by_margin(self, words: list) -> int:
        margins = getattr(self.model, "word_margins", None) or []
        beam2 = getattr(self.model, "beam2_words", None) or []
        if len(self.history) < 2 or len(margins) < len(words):
            return 0
        for end in range(min(common_prefix(self.history[-2], words), len(words) - 1), 0, -1):
            if not (SENTENCE_END.search(words[end - 1][0]) and not self._continues(words[end][1])):
                continue
            seg_words = [text for text, _ in words[:end]]
            if any(any(ch.isdigit() for ch in text) for text in seg_words):
                continue
            if min(margins[:end]) < self.sure_end_margin:
                continue
            if len(beam2) < end or [bare(text) for text in beam2[:end]] != [bare(text) for text in seg_words]:
                continue
            return end
        return 0

    def _surely_mid_by_margin(self, words: list) -> int:
        margins = getattr(self.model, "word_margins", None) or []
        beam2 = getattr(self.model, "beam2_words", None) or []
        if len(self.history) < 2 or len(margins) < len(words):
            return 0
        prev = self.history[-2]
        cp = min(common_prefix(prev, words), len(words) - 1, len(prev) - 1)
        best = 0
        for i in range(cp):
            text = words[i][0]
            if any(ch.isdigit() for ch in text) or margins[i] < self.sure_mid_margin:
                break
            if SENTENCE_END.search(text) and beam2 and (i >= len(beam2) or bare(beam2[i]) != bare(text)):
                break
            if not self._continues(words[i + 1][1]) and not self._continues(prev[i + 1][1]):
                best = i + 1
        return best

    def _surely_eol_by_edge(self, words: list, alignment, window_s: float) -> tuple[int, list | None]:
        if len(self.history) < 2 or not words or alignment is None:
            return 0, None
        if common_prefix(self.history[-2], words) < len(words):
            return 0, None
        if not SENTENCE_END.search(words[-1][0]):
            return 0, None
        alnum_words = [w for w in self._merge(words) if any(c.isalnum() for c in w)]
        if len(alnum_words) < EOL_EDGE_MIN_WORDS or KO_CLAUSE_CONNECTIVE.search(alnum_words[-1]):
            return 0, None
        seg_words = [text for text, _ in words]
        if any(any(ch.isdigit() for ch in text) for text in seg_words):
            return 0, None
        margins = getattr(self.model, "word_margins", None) or []
        beam2 = getattr(self.model, "beam2_words", None) or []
        min_margin = self.sure_end_margin if self.sure_end_margin is not None else DEFAULT_EOL_EDGE_MARGIN
        if len(margins) < len(words) or min(margins[: len(words)]) < min_margin:
            return 0, None
        if len(beam2) != len(words) or [bare(text) for text in beam2] != [bare(text) for text in seg_words]:
            return 0, None
        spans = self._spans(alignment, self.in_window + words)
        if spans is None or len(spans) < len(self.in_window) + len(words):
            return 0, spans
        _, end_t = spans[len(self.in_window) + len(words) - 1]
        return (len(words) if window_s - end_t >= self.eol_edge_sec else 0), spans

    def _ready_early_end(self, words: list, n: int, window: np.ndarray) -> tuple[int, int]:
        beam2 = getattr(self.model, "beam2_words", None) or []
        if len(self.history) < 2:
            return 0, 0
        cp = common_prefix(self.history[-2], words)
        sil = trailing_silence(window)
        ready_now, ready_eol = 0, 0
        for end in range(cp, n, -1):
            if not SENTENCE_END.search(words[end - 1][0]):
                continue
            seg_words = [text for text, _ in words[:end]]
            if any(any(ch.isdigit() for ch in text) for text in seg_words):
                continue
            if len(beam2) < end or [bare(text) for text in beam2[:end]] != [bare(text) for text in seg_words]:
                continue
            if end < len(words):
                if self._continues(words[end][1]):
                    continue
                ready_now = end
                break
            merged_end = self._merge(words[:end])
            if merged_end and KO_CLAUSE_CONNECTIVE.search(merged_end[-1]):
                continue
            ready_eol = end
            if sil >= EARLY_SPEAK_SILENCE_SEC:
                ready_now = end
                break
        return ready_now, ready_eol

    def _restart(self, t: int) -> None:
        target = max(self.cut, t - int(LOOP_RESTART_SEC * SR))
        self.cut = min(t, snap_grid(target, self.cut))
        self.in_window, self.history, self.partial = [], [], []
        self._empty_streak = 0

    def _hard_cut(self, t: int) -> None:
        restart = min(t, snap_grid(max(self.cut, t - int(self.keep * SR)), self.cut))
        head = self.audio[self.cut - self.offset : restart - self.offset]
        if self.in_window:
            head, restart = self._window(t), t
        words, _ = self._hypothesis(head, [i for _, ids in self.in_window for i in ids], False)
        self._add_final(words, self._scores(words))
        self.in_window, self.history, self.partial = [], [], []
        self._empty_streak = 0
        self.cut = restart

    def _keep_unconfirmed(self, t: int) -> None:
        restart = min(t, snap_grid(max(self.cut, t - int(self.keep * SR)), self.cut))
        if self.partial and self.languages:
            words, scores = self._decode_gap(self.audio[self.cut - self.offset : restart - self.offset])
            self._add_final(words, scores)
        self.history, self.partial = [], []
        self._empty_streak = 0
        self.cut = restart

    def _trim(self, alignment, t: int, window_s: float) -> None:
        if not self.in_window:
            self._keep_unconfirmed(t)
            return
        spans = self._spans(alignment, self.in_window)
        if spans is None:
            return
        last_units = {group[-1] for group in self._word_groups(self.in_window, by_letter=True)}
        ends_word = [i in last_units for i in range(len(self.in_window))]
        cut = best_cut(spans, ends_word, window_s, self.keep)
        if cut is None:
            return
        k, gap = cut
        delta = int((spans[k][1] + max(gap, 0) / 2) * SR)
        new_cut = snap_grid(self.cut + delta, self.cut)
        max_cut = t - int(self.keep * SR)
        if new_cut > max_cut:
            new_cut = max(self.cut, (max_cut // ENCODER_FRAME_SAMPLES) * ENCODER_FRAME_SAMPLES)
        if new_cut <= self.cut:
            new_cut = self.cut + delta
        self.cut = new_cut
        self.in_window = self.in_window[k + 1 :]

    def _spans(self, alignment, units: list):
        groups = self._word_groups(units, by_letter=True)
        texts = ["".join(units[i][0] for i in g) for g in groups]
        timed = [k for k, text in enumerate(texts) if any(c.isalnum() for c in text)]
        if not timed:
            return None
        times = self.model.align([texts[k] for k in timed], alignment, ANY_SPACED_LANGUAGE)
        if times is None:
            return None
        by_word = dict(zip(timed, times))
        spans, previous = [None] * len(units), (0.0, 0.0)
        for k, group in enumerate(groups):
            previous = by_word.get(k, (previous[1], previous[1]))
            for i in group:
                spans[i] = previous
        return spans

    def pop_secondary(self) -> list[dict]:
        out, self._secondary_queue = self._secondary_queue, []
        return out

    def _track_overlap(self, t: int, last: bool) -> None:
        thr = self.overlap_recovery_threshold
        if self.overlap_prob >= thr:
            if self._ov_start is None:
                floor = max(self.offset, self._ov_last_end - int(0.3 * SR))
                self._ov_start = max(floor, t - int(2.5 * SR))
                self._ov_primary_from = len(self.final)
            self._ov_end = t
            self._ov_quiet_hops = 0
        elif self._ov_start is not None:
            if self.overlap_prob < thr * 0.7:
                self._ov_quiet_hops += 1
            else:
                self._ov_quiet_hops = 0
        if self._ov_start is None:
            return
        span_samples = self._ov_end - self._ov_start
        ended = self._ov_quiet_hops >= 2
        too_long = (t - self._ov_start) >= int(6.5 * SR)
        if not (last or too_long or (ended and span_samples >= int(self.overlap_min_sec * SR))):
            return
        if span_samples < int(self.overlap_min_sec * SR):
            self._ov_start = None
            self._ov_quiet_hops = 0
            return
        start_s = max(self.offset, self._ov_start)
        end_s = min(t, self._ov_end + int(0.5 * SR))
        primary_from = self._ov_primary_from
        self._ov_start = None
        self._ov_quiet_hops = 0
        self._ov_last_end = max(self._ov_last_end, end_s)
        if end_s - start_s < int(self.overlap_min_sec * SR):
            return
        clip = self.audio[start_s - self.offset : end_s - self.offset]
        self._recover_overlap(clip, start_s / SR, end_s / SR, primary_from)

    def _script_language(self, text: str, detected: str) -> str:
        hangul = sum(1 for ch in text if "\uac00" <= ch <= "\ud7a3")
        latin = sum(1 for ch in text if ("a" <= ch <= "z") or ("A" <= ch <= "Z"))
        cjk = sum(1 for ch in text if ("\u3040" <= ch <= "\u30ff") or ("\u4e00" <= ch <= "\u9fff"))
        if hangul >= 2 and hangul >= latin:
            return "ko"
        if latin >= 4 and hangul == 0 and cjk == 0:
            if detected in LATIN_LANGUAGES:
                return detected
            return self.model.latin_language or "en"
        return detected

    def _recover_overlap(
        self, clip: np.ndarray, start_sec: float, end_sec: float, primary_from: int
    ) -> None:
        repo = str(Path(__file__).resolve().parents[4])
        if repo not in sys.path:
            sys.path.append(repo)
        from core.components.overlap.separator import is_novel_overlap_text

        sep = self.overlap_separator.separate(clip, sample_rate=SR)
        if not sep.tracks:
            return
        primary_window = self._join(self.final[max(0, primary_from - 24) :] + self.partial)
        if not primary_window.strip():
            return
        primary_text = " ".join([primary_window] + self._recent_secondary[-8:]).strip()
        primary_lang = self.lang or ""
        saved_lang, saved_latin, saved_spk = self.lang, self.latin_language, self.speaker
        spk_kw = (
            {
                "speaker_tracker": self.speaker_tracker,
                "speaker_lang_prior": self.speaker_lang_prior,
                "speaker_diarization": self.speaker_diarization,
                "speaker_learn": False,
            }
            if self.speaker_tracker is not None
            and (self.speaker_diarization or self.speaker_lang_prior > 0.0)
            else {}
        )
        try:
            for track in sep.tracks:
                words, _, lang = self.model.hypothesis_in(
                    track, self.languages, [], False, 0.0, self.num_beams, **spk_kw
                )
                if not words:
                    continue
                scores = self.model.word_scores if words else []
                tokens = sum(n for _, n in scores)
                conf = sum(s for s, _ in scores) / tokens if tokens else -1.0
                text = self._join(words).strip()
                if conf < self.overlap_min_confidence:
                    continue
                if not is_real_speech(text, conf) or ends_in_loop([i for _, ids in words for i in ids]):
                    continue
                cand_lang = self._script_language(text, lang or "")
                if not is_novel_overlap_text(
                    text,
                    primary_text,
                    candidate_lang=cand_lang,
                    primary_lang=primary_lang,
                ):
                    continue
                spk = getattr(self.model, "speaker", "") or ""
                if self.speaker_tracker is not None and self.speaker_diarization:
                    vec = getattr(self.model, "last_speaker_vec", None)
                    margin = float(getattr(self.model, "last_lang_margin", 0.0) or 0.0)
                    assigned = self.speaker_tracker.assign_vector(
                        vec, lang=cand_lang, lang_margin=margin, learn=True
                    )
                    if assigned:
                        spk = assigned
                self._secondary_queue.append(
                    {
                        "text": text,
                        "language": cand_lang,
                        "speaker": spk,
                        "confidence": round(conf, 3),
                        "start": round(start_sec, 2),
                        "end": round(end_sec, 2),
                    }
                )
                self._recent_secondary.append(text)
                if len(self._recent_secondary) > 16:
                    self._recent_secondary = self._recent_secondary[-16:]
                primary_text = f"{primary_text} {text}".strip()
                print(
                    f"[OVERLAP] {len(clip) / SR:.1f}s {cand_lang} {spk or '-'} {conf:.2f} kept: {said(text)}",
                    file=sys.stderr,
                    flush=True,
                )
        finally:
            self.lang, self.latin_language, self.speaker = saved_lang, saved_latin, saved_spk

    def recover_echo_bargein(
        self,
        mic_audio: np.ndarray,
        ref_audios: list[np.ndarray],
        spoken_text: str,
        *,
        min_confidence: float = -0.28,
    ) -> dict:
        if self.overlap_separator is None or mic_audio.size < int(0.8 * SR) or not ref_audios:
            return {"text": ""}
        repo = str(Path(__file__).resolve().parents[4])
        if repo not in sys.path:
            sys.path.append(repo)
        from core.components.echo.reference import heard_in, letters_of, pick_non_echo_track
        from core.components.transcription.cohere.speaker import voiced_slice

        clip = mic_audio[-int(6.0 * SR) :] if mic_audio.size > int(6.0 * SR) else mic_audio
        sep = self.overlap_separator.separate(clip, sample_rate=SR)
        if len(sep.tracks) < 2:
            return {"text": "", "pure_echo": True}
        clean_track, echo_s, clean_s = pick_non_echo_track(sep.tracks, ref_audios, SR)
        if clean_track is None:
            return {"text": "", "pure_echo": echo_s >= 15.0}
        if len(voiced_slice(clean_track, sr=SR, rms_thresh=0.003)) < int(0.35 * SR):
            return {"text": ""}
        saved_lang, saved_latin, saved_spk = self.lang, self.latin_language, self.speaker
        spk_kw = (
            {
                "speaker_tracker": self.speaker_tracker,
                "speaker_lang_prior": self.speaker_lang_prior,
                "speaker_diarization": self.speaker_diarization,
                "speaker_learn": False,
            }
            if self.speaker_tracker is not None
            and (self.speaker_diarization or self.speaker_lang_prior > 0.0)
            else {}
        )
        try:
            words, _, lang = self.model.hypothesis_in(
                clean_track, self.languages, [], False, 0.0, self.num_beams, **spk_kw
            )
            if not words:
                return {"text": ""}
            scores = self.model.word_scores if words else []
            tokens = sum(n for _, n in scores)
            conf = sum(s for s, _ in scores) / tokens if tokens else -1.0
            text = self._join(words).strip()
            if conf < min_confidence or not is_real_speech(text, conf):
                return {"text": ""}
            if ends_in_loop([i for _, ids in words for i in ids]):
                return {"text": ""}
            if spoken_text and heard_in(letters_of(text), letters_of(spoken_text)) >= 0.5:
                return {"text": ""}
            cand_lang = self._script_language(text, lang or "")
            spk = getattr(self.model, "speaker", "") or ""
            if self.speaker_tracker is not None and self.speaker_diarization:
                vec = getattr(self.model, "last_speaker_vec", None)
                margin = float(getattr(self.model, "last_lang_margin", 0.0) or 0.0)
                assigned = self.speaker_tracker.assign_vector(
                    vec, lang=cand_lang, lang_margin=margin, learn=True
                )
                if assigned:
                    spk = assigned
            print(
                f"[BARGEIN] {len(clip) / SR:.1f}s e={echo_s:.1f} c={clean_s:.1f} {cand_lang} {spk or '-'} {conf:.2f}: {said(text)}",
                file=sys.stderr,
                flush=True,
            )
            return {
                "text": text,
                "language": cand_lang,
                "speaker": spk,
                "confidence": round(conf, 3),
            }
        finally:
            self.lang, self.latin_language, self.speaker = saved_lang, saved_latin, saved_spk

    def _drop_read_audio(self) -> None:
        unused = self.cut - self.offset
        if self._ov_start is not None:
            unused = min(unused, self._ov_start - self.offset)
        if unused > 30 * SR:
            self.audio = self.audio[unused:]
            self.offset += unused


def load_overlap_detector():
    repo = str(Path(__file__).resolve().parents[4])
    if repo not in sys.path:
        sys.path.append(repo)
    from core.components.overlap.powerset import PowersetOverlapDetector

    detector = PowersetOverlapDetector()
    if not detector.available:
        raise RuntimeError(f"overlap_detection is on, but {detector.model_path} does not load")
    return detector


def load_overlap_separator():
    repo = str(Path(__file__).resolve().parents[4])
    if repo not in sys.path:
        sys.path.append(repo)
    from core.components.overlap.separator import TigerSeparator

    separator = TigerSeparator()
    if not separator.available:
        raise RuntimeError(f"overlap_recovery is on, but {separator.model_dir} does not load")
    return separator


async def serve(model: CohereModel, host: str, port: int) -> None:
    if hasattr(signal, "SIGUSR1"):
        try:
            faulthandler.register(signal.SIGUSR1, file=sys.stderr, all_threads=True)
        except (OSError, RuntimeError, ValueError):
            pass
    gpu = ThreadPoolExecutor(max_workers=1)
    embedder = CamPlusEmbedder()
    overlap_detector = None
    overlap_separator = None

    async def session(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        nonlocal overlap_detector, overlap_separator
        loop = asyncio.get_running_loop()

        async def reply(**fields) -> None:
            writer.write(json.dumps(fields, ensure_ascii=False).encode() + b"\n")
            await writer.drain()

        await reply(model=model.model_id, device=model.device, quant=model.quant)
        stream = None
        speaker_tracker = OnlineSpeakerTracker(embedder)
        try:
            while True:
                op, size = HEADER.unpack(await reader.readexactly(HEADER.size))
                payload = await reader.readexactly(size)
                if op == b"S":
                    start = json.loads(payload)
                    policy = start["policy"]
                    if (policy.get("overlap_detection") or policy.get("overlap_recovery")) and overlap_detector is None:
                        overlap_detector = load_overlap_detector()
                    if policy.get("overlap_recovery") and overlap_separator is None:
                        overlap_separator = load_overlap_separator()
                    if start.get("reset_speakers"):
                        speaker_tracker.reset(
                            threshold=policy.get("speaker_match_threshold", MATCH_LIKENESS)
                        )
                    stream = LocalAgreementStream(
                        model,
                        start["language"],
                        languages=start.get("languages"),
                        language_tail=start.get("language_tail") or 0.0,
                        speaker_tracker=speaker_tracker,
                        overlap_detector=overlap_detector,
                        overlap_separator=overlap_separator,
                        **policy,
                    )
                    await reply(final="", pending="", language=stream.lang)
                elif op == b"A":
                    pcm = np.frombuffer(payload, np.int16).astype(np.float32) / 32768.0
                    final = await loop.run_in_executor(gpu, _run_with_hang_watchdog, stream.feed, pcm)
                    await reply(
                        final=final,
                        pending=stream.partial_text(),
                        language=stream.lang,
                        latin=stream.latin_language,
                        **stream.new_words(),
                        ready_end=stream.ready_end_text,
                        ready_end_eol=stream.ready_end_eol_text,
                        step=stream.step_count,
                        speaker=stream.speaker,
                        speaker_scores=speaker_tracker.last_scores,
                        overlap=stream.overlap,
                        overlap_prob=stream.overlap_prob,
                        secondary=stream.pop_secondary(),
                    )
                elif op == b"E":
                    if stream is None or len(payload) < 4:
                        await reply(text="")
                        continue
                    meta_len = struct.unpack(">I", payload[:4])[0]
                    meta = json.loads(payload[4 : 4 + meta_len])
                    pcm = np.frombuffer(payload[4 + meta_len :], np.int16).astype(np.float32) / 32768.0
                    refs = [
                        np.frombuffer(base64.b64decode(item), np.int16).astype(np.float32) / 32768.0
                        for item in (meta.get("refs") or ())
                    ]
                    if stream.overlap_separator is None:
                        if overlap_separator is None:
                            overlap_separator = load_overlap_separator()
                        stream.overlap_separator = overlap_separator
                    result = await loop.run_in_executor(
                        gpu,
                        _run_with_hang_watchdog,
                        stream.recover_echo_bargein,
                        pcm,
                        refs,
                        meta.get("spoken_text") or "",
                    )
                    await reply(**result)
                elif op == b"W":
                    pcm = np.frombuffer(payload, np.int16).astype(np.float32) / 32768.0
                    final = await loop.run_in_executor(gpu, _run_with_hang_watchdog, stream.feed_whole, pcm)
                    await reply(
                        final=final,
                        pending="",
                        language=stream.lang,
                        latin=stream.latin_language,
                        **stream.new_words(),
                        speaker=stream.speaker,
                        speaker_scores=speaker_tracker.last_scores,
                        secondary=stream.pop_secondary(),
                    )
                    stream = None
                elif op == b"F":
                    final = await loop.run_in_executor(gpu, _run_with_hang_watchdog, stream.close)
                    await reply(
                        final=final,
                        pending="",
                        language=stream.lang,
                        latin=stream.latin_language,
                        **stream.new_words(),
                        speaker=stream.speaker,
                        speaker_scores=speaker_tracker.last_scores,
                        secondary=stream.pop_secondary(),
                    )
                    stream = None
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            try:
                await reply(error=f"{type(e).__name__}: {e}")
            except Exception:
                pass
            if is_fatal_cuda_error(e):
                print(f"[FATAL-CUDA] exiting worker so supervisor restarts cleanly: {e}", file=sys.stderr, flush=True)
                os._exit(1)
        finally:
            writer.close()

    server = await asyncio.start_server(session, host, port)
    print(f"serving {model.model_id} on {model.device} at {host}:{port}", flush=True)
    async with server:
        await server.serve_forever()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device")
    ap.add_argument("--quant")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    args = ap.parse_args()
    asyncio.run(serve(CohereModel(args.model, args.device, args.quant), args.host, args.port))


if __name__ == "__main__":
    main()
