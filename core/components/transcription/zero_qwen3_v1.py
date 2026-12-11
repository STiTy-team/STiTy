import asyncio
import hashlib
import re
import time
import unicodedata
import uuid

import numpy as np

from core.utils import audio as audio_mod
from core.utils import cache, langs, stream, timing

from . import transcribers
from ..registry import Speech, Transcribed
from ..vad import speech_check
from .base import Transcriber
from .qwen3 import MAX_MODEL_LEN, resolve_model
from .tail_language import TailLanguage, header_code as _header_code

SEG = "<SEG>"
ASR_TEXT = "<asr_text>"
CHUNK_SAMPLES = 2 * audio_mod.SAMPLING_RATE

# seg_confirm 에서 SEG 뒤에 이만큼 단어가 붙어 나오면 그 SEG 를 확정된 것으로 본다.
# 끝 SEG 를 들고 있다가 다음 디코딩에서 말이 붙은 경우도 같은 기준으로 확정된다.
SEG_MIN_TAIL_WORDS = 1

# switch_snap_to_seg 에서 자른 문장이 디코딩의 마지막 단어로 끝나면, 그 단어가 끝난 뒤 이만큼 지나서 슬롯을 새로 시작한다.
HELD_SEG_GAP_SEC = 0.1

# switch_speech_check 에서 언어 전환 앞 글이 놓인 구간을 새 VAD 로 다시 들을 때, 그 구간 앞뒤로 이만큼 더 듣는다.
# silero 는 512 샘플(32ms) 단위로 보므로, 짧은 단어 하나만으로는 판정이 서지 않는다.
SWITCH_SPEECH_PAD_SEC = 0.1
# seg_speech_check 도 같은 여유로 듣는다.
SEG_SPEECH_PAD_SEC = SWITCH_SPEECH_PAD_SEC
# switch_carried_head aligns the carried sentence to the slot's audio this far past the change
# the timeline places, which sits halfway between two 0.5 s steps, so its last word is not cut off.
SWITCH_HEAD_PAD_SEC = 0.3

# align_drop_loop 에서 슬롯 글을 오디오에 맞춰 반복 환각을 찾는 기준. 길이가 LOOP_ZERO_SEC 보다 짧은 단어가
# LOOP_ZERO_RUN 개 이어지거나, 단어가 슬롯 끝 너머에 놓이거나, 한 단어에 글자가 초당 LOOP_CHARS_PER_SEC 넘게 몰리면
# (붙여 쓴 "아아아…") 그 단어부터는 들은 소리가 없는 글이다. 북극성 w 디코딩 210개에서 반복 8개를 모두, 실제 반복
# ("2차 2차 2차", "Cheers. Cheers. Cheers.")과 보통 출력 200개는 하나도 걸지 않은 값이다 (보통 출력은 짧은 단어가
# 최대 2개 연속, 초당 최대 225자).
LOOP_ZERO_SEC = 0.04
LOOP_ZERO_RUN = 3
LOOP_CHARS_PER_SEC = 1000

# seg_cut_tail_lid 에서 <SEG> 뒤 소리의 언어를 볼 최소 길이. 이보다 짧으면 보지 않고 슬롯을 잇는다.
TAIL_LID_MIN_SAMPLES = int(0.3 * audio_mod.SAMPLING_RATE)

# seg_tail_parallel 에서 꼬리 소리만 따로 디코딩해 볼 최소 길이. 이보다 짧으면 따로 들은 결과를 믿지 않고 기다린다.
TAIL_ALONE_MIN_SAMPLES = int(0.5 * audio_mod.SAMPLING_RATE)

# 슬롯 오디오 길이가 이 길이를 넘을 경우에는 강제로 커밋하고 비우기
MAX_SLOT_SAMPLES = 30 * audio_mod.SAMPLING_RATE # Whisper 창 길이 30초 기준


async def load_model(path: str, gpu_memory_utilization: float) -> tuple:
    from qwen_asr.core.transformers_backend import Qwen3ASRProcessor
    from qwen_asr.core.vllm_backend import Qwen3ASRForConditionalGeneration
    from vllm import ModelRegistry, SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.engine.async_llm_engine import AsyncLLMEngine

    ModelRegistry.register_model("Qwen3ASRForConditionalGeneration", Qwen3ASRForConditionalGeneration)
    engine = AsyncLLMEngine.from_engine_args(
        AsyncEngineArgs(
            model=path, gpu_memory_utilization=gpu_memory_utilization, max_model_len=MAX_MODEL_LEN
        )
    )
    processor = Qwen3ASRProcessor.from_pretrained(path, fix_mistral_regex=True)

    def prompt(context: str = "") -> str:
        # Qwen3-ASR reads earlier text, if any, from the system message.
        return processor.apply_chat_template(
            [
                {"role": "system", "content": context},
                {"role": "user", "content": [{"type": "audio", "audio": ""}]},
            ],
            add_generation_prompt=True,
            tokenize=False,
        )

    return engine, prompt, SamplingParams(temperature=0.0, max_tokens=128)


@transcribers.register("zero-qwen3-v1")
class ZeroQwen3V1Transcription(Transcriber):
    # The pipeline hands its langid part over here, if one is configured (timeline mode).
    lid = None

    SETTINGS = {
        "model": ("model_path", resolve_model),
        "record_decodes": ("record_decodes", bool),
        "seg_confirm": ("seg_confirm", bool),
        "seg_min_tail_words": ("seg_min_tail_words", int),
        "seg_hold_tail_words": ("seg_hold_tail_words", int),
        "seg_tail_parallel": ("seg_tail_parallel", bool),
        "switch_snap_to_seg": ("switch_snap_to_seg", bool),
        "switch_snap_always": ("switch_snap_always", bool),
        "aligner": ("aligner", str),
        "context_sentences": ("context_sentences", int),
        "carry_sentence": ("carry_sentence", bool),
        "drop_other_languages": ("drop_other_languages", bool),
        "lid_switch_steps": ("lid_switch_steps", int),
        "lid_hold_sec": ("lid_hold_sec", float),
        "flush_trim_tail": ("flush_trim_tail", float),
        "align_drop_loop": ("align_drop_loop", bool),
        "seg_cut_min_gap": ("seg_cut_min_gap", float),
        "seg_cut_tail_lid": ("seg_cut_tail_lid", float),
        "seg_cut_tail_alone": ("seg_cut_tail_alone", bool),
        "switch_carried_head": ("switch_carried_head", bool),
        "loop_cut_at_seg": ("loop_cut_at_seg", bool),
        "seg_tail_alone_each": ("seg_tail_alone_each", bool),
        "switch_keep_straddling": ("switch_keep_straddling", bool),
        "switch_decode_to_change": ("switch_decode_to_change", bool),
        "seg_cut_tail_min_sec": ("seg_cut_tail_min_sec", float),
        "switch_speech_check": ("switch_speech_check", bool),
        "seg_speech_check": ("seg_speech_check", bool),
    }

    async def load(self) -> None:
        path = self.settings["model_path"]
        gpu = self.cfg.stity.gpu_memory_utilization
        key = ("zero-qwen3-v1", path, gpu)
        self.engine, self.prompt, self.params = await cache.load(key, lambda: load_model(path, gpu))
        self.tails = TailLanguage(self.engine, self.prompt, self.params)
        self.silence_check = None
        if self.settings.get("flush_trim_tail") or self.settings.get("switch_speech_check") \
                or self.settings.get("seg_speech_check"):
            self.silence_check = await speech_check.load()
        self.aligner = None
        if self.settings.get("aligner"):
            name = self.settings["aligner"]
            self.aligner = await cache.load(("zero-aligner", name), lambda: load_aligner(name))

    def start(self, languages: list[str] | None = None, vad=None, **_) -> None:
        self._vad = vad
        self._allowed = [code for code in (langs.norm_code(x) for x in languages or []) if code]
        self._heard = 0
        self._language = ""
        self._recent = []
        self._reset()

    async def transcribe(self, audio: bytes) -> list:
        samples = audio_mod.from_pcm_bytes(audio)
        self._heard += len(samples)
        self._audio = np.concatenate([self._audio, samples])
        self._undecoded += len(samples)
        if self._undecoded < CHUNK_SAMPLES:
            return []

        await self._decode()

        # SEG 가 안 끝나 슬롯이 30초를 넘을 경우에는 전부 커밋하고 슬롯 비우기
        if len(self._audio) > MAX_SLOT_SAMPLES:
            return await self.flush("limit")

        if self.lid is not None and self.aligner is not None:
            # The pipeline feeds the langid; its timeline scoring runs off the loop, so wait
            # until every step the heard audio allows is in.
            await self.lid._settle()
            held = self._hold_on_header_change()
            switched = await self._commit_at_switch(held)
            if switched is not None:
                self._switch_hold = None
                return switched
            # _commit_at_switch drops the hold when the held text has no speech under it.
            if held is not None and self._switch_hold is not None:
                waited = (self._heard - held[2]) / audio_mod.SAMPLING_RATE
                if waited < self.settings.get("lid_hold_sec", 4.0):
                    return []
                # The timeline never saw a switch: the new header corrected the old one.
                self._switch_hold = None

        if self.settings.get("seg_confirm"):
            return await self._commit_confirmed()

        before, seg, tail = self._decoded.rpartition(SEG)
        out = self._commit(before + seg, "seg")

        # SEG 로 딱 끝났다 -> 오디오/커밋 텍스트를 버리고 새 슬롯 시작하기
        # TODO: 여기에서 문제 발생하는거일수도??
        if seg and not tail.strip():
            self._reset()

        return out

    async def _commit_confirmed(self) -> list:
        """Commits a <SEG> only once the model has stood by it.

        - A <SEG> followed by at least seg_min_tail_words words was written after hearing
          what comes next: commit through it now. With an aligner the slot restarts there,
          keeping the audio from the middle of the pause at that <SEG>; without one the slot
          goes on.
        - A <SEG> at the very end may be a breath: hold it. If the next decode still ends
          there with nothing new, commit and reset; if words follow, the rule above takes it
          (with the default of one word, as soon as anything follows).
        - With seg_hold_tail_words, when the words after that <SEG> end on a <SEG> of their
          own and are no more than that many, they are a whole short sentence the next slot
          would hear without its context: wait one decode instead. If it adds nothing, commit all and reset; if it adds
          words, the cut moves past that sentence. Only one decode in a row waits like this.
          With seg_tail_parallel the tail's audio is decoded alone right away, as the new
          slot would hear it; if that names the same language and starts with the same words,
          the slot is cut now without waiting, and that decode becomes the new slot's first.
        - A decode that adds nothing tells nothing and changes nothing.
        VAD end and the 30 s limit still flush everything.
        """
        pending = self._decoded[len(self._committed) :]
        if not pending.strip():
            return []
        need = self.settings.get("seg_min_tail_words", SEG_MIN_TAIL_WORDS)
        cut = None
        for found in re.finditer(re.escape(SEG), pending):
            if len(_words(pending[found.end() :])) >= need:
                cut = found.end()
        if cut is not None and self.settings.get("seg_tail_alone_each"):
            cut = await self._first_switch_seg(pending, cut) or cut
        out, alone = [], None
        waited, self._tail_waited = self._tail_waited, False
        hold = self.settings.get("seg_hold_tail_words", 0)
        if cut is not None and pending[cut:].rstrip().endswith(SEG) \
                and len(_words(pending[cut:])) <= hold:
            if self._held is not None and _words(self._held) == _words(pending):
                through, _ = await self._drop_loop(self._committed + pending)
                out = await self._commit_heard(through)
                self._reset()
                return out
            if not waited and self.settings.get("seg_tail_parallel") and self.aligner is not None:
                alone = await self._tail_alone(pending, cut)
            if not waited and alone is None:
                if self.settings.get("record_decodes"):
                    stream.record("tail_hold", slot_start=self._slot_start(),
                                  tail=pending[cut:].strip())
                self._held, self._tail_waited = pending, True
                return out
        if cut is not None:
            through = self._committed + pending[:cut]
            kept, end = await self._drop_loop(through)
            if end is not None:
                # The model looped inside what it was about to commit: commit what has audio
                # under it and hear the rest again in a new slot.
                if self.settings.get("loop_cut_at_seg"):
                    kept, end = await self._confirmed_before_loop(kept, end)
                out = self._commit(kept, "seg")
                carry = self._audio[end:]
                self._reset()
                self._audio, self._undecoded = carry, len(carry)
                return out
            if alone is not None:
                found = alone[0]
            else:
                found = await self._pause_at(through) if self.aligner is not None else None
            header = re.match(r"language \S*" + re.escape(ASR_TEXT), self._decoded)
            out = await self._commit_heard(through)
            pending = pending[cut:]
            if found is not None:
                at, sentence_at = found
                last = [p for p in through.split(SEG) if p.strip()][-1].rpartition(ASR_TEXT)[2]
                if self.settings.get("carry_sentence") and sentence_at is not None and header:
                    # Keep the sentence just committed, as audio and as already-written text,
                    # so the new slot starts with both kinds of context and does not write it again.
                    carry = self._audio[sentence_at:]
                    self._reset()
                    self._committed = self._decoded = f"{header.group()}{' '.join(last.split())} {SEG}"
                else:
                    carry = self._audio[at:]
                    first = self._alone_first
                    self._reset()
                    if header and pending.rstrip().endswith(SEG) and _words(pending):
                        # The sentence after the cut, as this decode wrote it, with its header:
                        # the new slot starts with its audio (switch_carried_head).
                        self._carried = header.group() + pending.strip()
                    if first is not None and first[0] == len(carry):
                        # seg_cut_tail_alone already decoded exactly this audio as a new slot.
                        self._audio = carry
                        self._decoded, self._decoded_len, self._undecoded = first[1], len(carry), 0
                        return out
                self._audio, self._undecoded = carry, len(carry)
                if alone is not None and not self.settings.get("carry_sentence"):
                    # The tail was already decoded alone on exactly this audio.
                    self._decoded, self._decoded_len, self._undecoded = alone[1], len(carry), 0
                return out
        if not pending.rstrip().endswith(SEG):
            self._held = None
            return out
        if self._held is not None and _words(self._held) == _words(pending):
            through, _ = await self._drop_loop(self._committed + pending)
            out += await self._commit_heard(through)
            self._reset()
            return out
        self._held = pending
        return out

    async def _commit_heard(self, through: str, reason: str = "seg") -> list:
        """Commits through `through` (a <SEG>, or the whole slot at the stream end), unless
        seg_speech_check finds no speech under the new words: then they are passed over - written
        over nothing, as when the context sentences are copied into a slot with little in it -
        and nothing is emitted."""
        if await self._seg_heard(through):
            return self._commit(through, reason)
        self._committed = through
        return []

    async def _seg_heard(self, through: str) -> bool:
        """With seg_speech_check, whether the text about to be committed through a <SEG> or at
        the stream end (`through` past what is committed) sits on speech. The decoded slot is aligned to its
        audio and the span of the new words (plus SEG_SPEECH_PAD_SEC each side) is heard again
        by a fresh VAD; no 32 ms frame reaching SPEECH_PROB means the model wrote it from
        nothing, as when it copies its context sentences into a slot that holds only a filler."""
        if not self.settings.get("seg_speech_check") or self.silence_check is None or self.aligner is None:
            return True
        units = await self._align_slot()
        done = _kept_chars(self._committed.rpartition(ASR_TEXT)[2].replace(SEG, " "))
        upto = _kept_chars(through.rpartition(ASR_TEXT)[2].replace(SEG, " "))
        new, count = [], 0
        for u in units:
            start, count = count, count + _kept_chars(u.text)
            if start >= done and count <= upto:
                new.append(u)
        if not new:
            return True
        sr = audio_mod.SAMPLING_RATE
        lo = max(0, int((new[0].start_time - SEG_SPEECH_PAD_SEC) * sr))
        hi = min(len(self._audio), int((new[-1].end_time + SEG_SPEECH_PAD_SEC) * sr))
        prob = await asyncio.to_thread(self.silence_check.max_prob, self._audio[lo:hi])
        heard = prob >= speech_check.SPEECH_PROB
        if self.settings.get("record_decodes"):
            stream.record("seg_speech_check", slot_start=self._slot_start(),
                          text=" ".join(u.text for u in new)[:40], start=round(new[0].start_time, 3),
                          end=round(new[-1].end_time, 3), max_prob=round(prob, 3), kept=heard)
        return heard

    async def _tail_alone(self, pending: str, cut: int) -> tuple[tuple[int, int | None], str] | None:
        """Decodes the audio after the cut at `cut` alone, as a new slot would, and returns the
        cut and that decode when it names the slot's language and starts with the tail's words."""
        through = self._committed + pending[:cut]
        found = await self._pause_at(through)
        if found is None:
            return None
        audio = self._audio[found[0] :]
        if len(audio) < TAIL_ALONE_MIN_SAMPLES:
            return None
        keep = self.settings.get("context_sentences", 0)
        just = [" ".join(p.split()) for p in through.rpartition(ASR_TEXT)[2].split(SEG) if p.strip()]
        context = " ".join((self._recent + just)[-keep:]) if keep else ""
        started = time.perf_counter()
        request = {"prompt": self.prompt(context), "multi_modal_data": {"audio": [audio]}}
        async for out in self.engine.generate(request, self.params, request_id=str(uuid.uuid4())):
            pass
        text = out.outputs[0].text
        tail, alone = _words(pending[cut:]), _words(text)
        agree = bool(tail) and alone[: len(tail)] == tail and _header_code(text) == _header_code(self._decoded)
        if self.settings.get("record_decodes"):
            stream.record("tail_alone", slot_start=self._slot_start(), cut=found[0],
                          tail=pending[cut:].strip(), output=text, agree=agree,
                          dur=round(time.perf_counter() - started, 4))
        return (found, text) if agree else None

    def _switch_at(self) -> tuple[float, str, str] | None:
        """Where, inside the slot, the langid's audio language timeline says the language changes: the
        time (seconds into the slot) halfway between the last step of the old language and the
        first of the new, when lid_switch_steps steps in a row are in the new one."""
        from core.components.langid.audio.decide import smooth

        lid, need = self.lid, self.settings.get("lid_switch_steps", 2)
        start = self._slot_start() / audio_mod.SAMPLING_RATE
        steps = [(t, sc, q) for (t, sc), q in zip(lid.steps, lid.silent) if t >= start]
        if len(lid.candidates) < 2 or len(steps) < need + 1:
            return None
        posts = smooth([sc for _, sc, _ in steps], lid.candidates, lid.settings.get("p_stay", 0.8))
        conf = lid.settings.get("conf", 0.5)
        labels = [
            None if q or sc is None or max(p.values()) < conf else max(p, key=p.get)
            for (_, sc, q), p in zip(steps, posts)
        ]
        known = [(t, lab) for (t, _, _), lab in zip(steps, labels) if lab]
        if not known:
            return None
        old = known[0][1]
        for i in range(1, len(known) - need + 1):
            if all(lab != old and lab == known[i][1] for _, lab in known[i : i + need]):
                return (known[i - 1][0] + known[i][0]) / 2 - start, old, known[i][1]
        return None

    def _hold_on_header_change(self) -> tuple[str, int, int] | None:
        """The decode to keep while the timeline catches up: when this decode names another
        language than the one before it in the same slot, the one before (text, the audio length
        it heard, when the hold began). The timeline places a step only once 2 s of audio after
        it are in, so the change is seen in the header first."""
        if self._switch_hold is None:
            before, now = (_header_code(d) for d in (self._prev[0], self._decoded))
            if before and now and before != now:
                self._switch_hold = (self._prev[0], self._prev[1], self._heard)
                if self.settings.get("record_decodes"):
                    stream.record("lang_hold", slot_start=self._slot_start(),
                                  old=before, new=now)
        return self._switch_hold

    async def _commit_at_switch(self, held: tuple[str, int, int] | None = None) -> list | None:
        """With a langid part: when the language changes inside the slot, commit what was said
        before the change and restart the slot there.

        The text comes from the latest decode written in the old language - the decode that
        heard the new language often rewrites the slot in it and drops the old sentence. That
        text is aligned to the audio it was decoded from; the words ending before the change are
        committed (reason "lang") and the slot restarts halfway to the next word.

        With switch_snap_to_seg, while a short closed tail is being waited on
        (seg_hold_tail_words), the timeline's change time is only taken as an upper bound: the
        commit goes back to the last <SEG> before it, so a sentence the model closed is never
        split, and the slot restarts in the pause after that sentence. With no <SEG> before the
        change, the words before it are committed as usual. With switch_snap_always as well, every
        language change is committed this way, not only those met while waiting.

        With switch_keep_straddling, the first word that starts before the change but ends after
        it is kept too, and the slot restarts no later than SWITCH_HEAD_PAD_SEC past the change.
        With switch_decode_to_change, a source decode that stopped short of the change is first
        continued up to it (_decoded_to_change).
        """
        found = self._switch_at()
        if found is None:
            return None
        at, old, new = found
        sources = [held[:2]] if held else []
        for decoded, length in sources + [(self._decoded, len(self._audio)), self._prev]:
            named = re.match(r"language (\S+?)" + re.escape(ASR_TEXT), decoded or "")
            if named and langs.norm_code(named.group(1)) == old and decoded.startswith(self._committed):
                break
        else:
            head = self._carried_in_language(at, old)
            if head is None:
                return None
            decoded, length = head
            named = re.match(r"language (\S+?)" + re.escape(ASR_TEXT), decoded)
        decoded, length = await self._decoded_to_change(decoded, length, at)
        header, body = named.group(), decoded[named.end() :]
        text = " ".join(body.replace(SEG, " ").split())
        if not text:
            return None
        audio = self._audio[:length]
        result = await asyncio.to_thread(
            self.aligner.align, (audio, audio_mod.SAMPLING_RATE), text, named.group(1)
        )
        units = list(result[0])
        if self.settings.get("align_drop_loop"):
            loop = _loop_start(units, length / audio_mod.SAMPLING_RATE)
            if loop is not None:
                self._record_loop("lang", units, loop)
                units = units[:loop]
        kept = [u for u in units if u.end_time <= at + 0.15]
        straddled = False
        if self.settings.get("switch_keep_straddling") and len(kept) < len(units) \
                and units[len(kept)].start_time < at:
            # A word that starts before the change but that the aligner stretched past it (the
            # last word before a pause often is) was said in the old language: keep it.
            kept, straddled = units[: len(kept) + 1], True
        snapped = False
        if kept and self.settings.get("switch_snap_to_seg") \
                and (self._tail_waited or self.settings.get("switch_snap_always")):
            done, ends = 0, {}
            for i, u in enumerate(units):
                done += _kept_chars(u.text)
                ends[done] = i
            closed = [n for n in _seg_counts(body) if n in ends and ends[n] < len(kept)]
            if closed:
                kept, snapped = units[: ends[closed[-1]] + 1], True
        if not kept:
            return None
        if self.settings.get("switch_speech_check") and self.silence_check is not None:
            lo = max(0, int((kept[0].start_time - SWITCH_SPEECH_PAD_SEC) * audio_mod.SAMPLING_RATE))
            hi = min(length, int((kept[-1].end_time + SWITCH_SPEECH_PAD_SEC) * audio_mod.SAMPLING_RATE))
            prob = self.silence_check.max_prob(audio[lo:hi])
            heard = prob >= speech_check.SPEECH_PROB
            if self.settings.get("record_decodes"):
                stream.record("switch_speech_check", slot_start=self._slot_start(), at=at, old=old, new=new,
                              text=" ".join(u.text for u in kept)[:40], start=round(kept[0].start_time, 3),
                              end=round(kept[-1].end_time, 3), max_prob=round(prob, 3), kept=heard)
            if not heard:
                # The old-language text sits on no speech: it was made up from silence, and the decode
                # in the new language corrected it. Drop the hold; the usual rules take the slot.
                self._switch_hold = None
                return None
        k = len(kept) - 1
        if snapped:
            cut = (units[k].end_time + units[k + 1].start_time) / 2 if k + 1 < len(units) \
                else min(units[k].end_time + HELD_SEG_GAP_SEC, length / audio_mod.SAMPLING_RATE)
        else:
            cut = (units[k].end_time + units[k + 1].start_time) / 2 if k + 1 < len(units) else at
            cut = min(cut, at + 0.3)
        if straddled:
            # The stretched word's end is not where the new language starts: the change is.
            cut = min(cut, at + 0.3)
        through = header + _prefix_kept(body, sum(_kept_chars(u.text) for u in kept))
        sample = int(cut * audio_mod.SAMPLING_RATE)
        # Everything before the change may be committed already: with seg_cut_min_gap a <SEG>
        # the aligner saw no pause at was committed without cutting the slot. The slot still
        # restarts at the change, or the new language is written under the old header.
        done = len(through) <= len(self._committed)
        if done and not (self.settings.get("seg_cut_min_gap") and 0 < sample < len(self._audio)):
            return None
        if self.settings.get("record_decodes"):
            stream.record("lang_switch", slot_start=self._slot_start(), at=at, old=old,
                          new=new, cut=sample, last=units[k].text, snapped=snapped,
                          straddled=straddled, already_committed=done)
        out = [] if done else self._commit(through, "lang")
        carry = self._audio[sample:]
        self._reset()
        self._audio, self._undecoded = carry, len(carry)
        return out

    async def _decoded_to_change(self, decoded: str, length: int, at: float) -> tuple[str, int]:
        """With switch_decode_to_change: when the old-language decode the switch takes its text
        from was made before the slot's audio reached the change, the old-language words said
        between its end and the change are in no decode. The audio up to the change (plus
        SWITCH_HEAD_PAD_SEC) is decoded once more with that decode as a fixed prefix, so the model
        only continues it in the old language, and that longer text is used instead."""
        if not self.settings.get("switch_decode_to_change"):
            return decoded, length
        sr = audio_mod.SAMPLING_RATE
        upto = min(len(self._audio), int((at + SWITCH_HEAD_PAD_SEC) * sr))
        if upto - length < int(SWITCH_HEAD_PAD_SEC * sr):
            return decoded, length
        request = {
            "prompt": self.prompt(self._context) + decoded,
            "multi_modal_data": {"audio": [self._audio[:upto]]},
        }
        async for out in self.engine.generate(request, self.params, request_id=str(uuid.uuid4())):
            pass
        added = out.outputs[0].text
        if self.settings.get("record_decodes"):
            stream.record("switch_decode_to_change", slot_start=self._slot_start(), at=at,
                          before=length, after=upto, added=added[:60])
        return decoded + added, upto

    async def _pause_at(self, through: str) -> tuple[int, int | None] | None:
        """The sample in the slot halfway between the last word of `through` and the next one,
        and where the last sentence of `through` starts (halfway from the word before it).

        The whole decoded slot is aligned so the next word's start is known; aligned units
        are mapped back by counting the characters the aligner keeps.
        """
        header, _, body = self._decoded.rpartition(ASR_TEXT)
        language = "Korean" if "Korean" in header or not header else header.split()[-1]
        text = " ".join(body.replace(SEG, " ").split())
        before = _kept_chars(through.rpartition(ASR_TEXT)[2].replace(SEG, " "))
        if not text or not before:
            return None
        pieces = [p for p in through.split(SEG) if p.strip()]
        lead = before - _kept_chars(pieces[-1].rpartition(ASR_TEXT)[2]) if pieces else None
        audio = self._audio
        self._alone_first = None
        units, done, sentence_at = await self._align_slot(), 0, None
        for i, unit in enumerate(units):
            if done == lead:
                start = (units[i - 1].end_time + unit.start_time) / 2 if i else 0.0
                sentence_at = int(start * audio_mod.SAMPLING_RATE)
            done += _kept_chars(unit.text)
            if done == before:
                if i + 1 >= len(units):
                    return None
                at = (unit.end_time + units[i + 1].start_time) / 2
                sample = int(at * audio_mod.SAMPLING_RATE)
                # With seg_cut_min_gap, a <SEG> with no pause after it ("I <SEG> think") is
                # committed as text but the slot is not cut there: a new slot starting on the
                # verb has the model make up a subject ("You <SEG> didn't ...") and commit it again.
                min_gap = self.settings.get("seg_cut_min_gap")
                no_pause = bool(min_gap) and units[i + 1].start_time - unit.end_time < min_gap
                other = await self._tail_other_language(audio[sample:], header) if no_pause else None
                if other is not None and other >= self.settings["seg_cut_tail_lid"]:
                    no_pause = False
                if no_pause and self.settings.get("seg_cut_tail_alone"):
                    first = await self._tail_in_other_language(audio[sample:], header)
                    if first is not None:
                        no_pause = False
                        self._alone_first = (len(audio) - sample, first)
                if self.settings.get("record_decodes"):
                    stream.record("align", slot_start=self._heard - self._trimmed - len(audio), cut=sample,
                                  sentence_start=sentence_at, last=unit.text, next=units[i + 1].text,
                                  last_end=unit.end_time, next_start=units[i + 1].start_time,
                                  kept_slot=no_pause, tail_other=other)
                if no_pause:
                    return None
                return (sample, sentence_at) if 0 < sample < len(audio) else None
            if done > before:
                return None
        return None

    async def _first_switch_seg(self, pending: str, cut: int) -> int | None:
        """With seg_tail_alone_each, the end of the first <SEG> in pending[:cut] (before the last
        one) whose following audio, decoded alone, the model writes in another session language.

        A decode can run several sentences past a language change before any <SEG> is cut, and the
        model keeps the slot's header over them: "got lunch. <SEG> 아, 됐어요. <SEG> 됐어요. <SEG>
        다시" under "language English". seg_cut_tail_alone only hears the audio after the <SEG>
        the slot would be cut at, so the Korean before it is committed as English, and when the
        timeline sees the change later the slot restarts there and hears it again. Each earlier
        <SEG> is checked the same way, first to last; the slot is then cut at the first that
        changes language, as seg_cut_tail_alone cuts at the last."""
        header = self._decoded.rpartition(ASR_TEXT)[0]
        if not header.strip() or self.aligner is None:
            return None
        units = await self._align_slot()
        ends, done = {}, 0
        for i, unit in enumerate(units):
            done += _kept_chars(unit.text)
            ends[done] = i
        segs, samples = [], []
        for found in re.finditer(re.escape(SEG), pending[:cut]):
            if found.end() >= cut:
                break
            before = (self._committed + pending[: found.start()]).rpartition(ASR_TEXT)[2]
            i = ends.get(_kept_chars(before.replace(SEG, " ")))
            if i is None or i + 1 >= len(units):
                continue
            segs.append((found, before))
            samples.append(int((units[i].end_time + units[i + 1].start_time) / 2 * audio_mod.SAMPLING_RATE))
        hit = await self.tails.first_other(self._audio, samples, header, self._allowed,
                                           self._tail_min_samples(), self._context,
                                           self._slot_start(), bool(self.settings.get("record_decodes")))
        if hit is None:
            return None
        found, before = segs[hit[0]]
        if self.settings.get("record_decodes"):
            stream.record("seg_tail_switch", slot_start=self._slot_start(),
                          before=before.strip()[-40:],
                          after=pending[found.end() : cut].strip()[:40], cut=samples[hit[0]])
        return found.end()

    async def _tail_other_language(self, tail: np.ndarray, header: str) -> float | None:
        """With seg_cut_tail_lid, how sure the langid's scorer is that the audio after a <SEG> the
        slot would go on through is not in the slot's language. A short reply in the other
        language right after a sentence ("보입니까? <SEG> Yes, exactly") has no pause before it
        either, and the timeline needs a second of audio after each step to see it."""
        if not self.settings.get("seg_cut_tail_lid") or self.lid is None or len(tail) < self._tail_min_samples():
            return None
        from core.components.langid.audio.decide import normalise

        slot = langs.norm_code(header.split()[-1]) if header.strip() else ""
        cands = tuple(self.lid.candidates)
        if slot not in cands or len(cands) < 2:
            return None
        scorer = next(iter(self.lid.scorers.values()))
        probs = normalise(await asyncio.to_thread(scorer.scores, tail, cands), cands)
        return None if probs is None else round(1.0 - probs[slot], 3)

    def _tail_min_samples(self) -> int:
        """The shortest audio after a <SEG> whose language seg_cut_tail_lid / seg_cut_tail_alone judge
        (seg_cut_tail_min_sec, else TAIL_LID_MIN_SAMPLES); shorter, the slot goes on."""
        sec = self.settings.get("seg_cut_tail_min_sec")
        return int(sec * audio_mod.SAMPLING_RATE) if sec else TAIL_LID_MIN_SAMPLES

    def _carried_in_language(self, at: float, old: str) -> tuple[str, int] | None:
        """With switch_carried_head, when the timeline sees the language change inside the slot
        but no decode of the slot was written in the old language: the sentence the slot before
        wrote after the <SEG> it was cut at, when it is in the old language, and the length of
        audio up to the change (plus SWITCH_HEAD_PAD_SEC).

        A slot cut at a <SEG> starts with the audio of the sentence after it. When that sentence
        is the last one before a language change, the new slot's first decode often already hears
        the new language and writes the whole slot in it, so the old sentence comes out misheard
        ("Mild is my friend" as "마늘은 my friend"). The slot before heard the sentence with the
        audio leading up to it and wrote it in its own language. Only for a slot with nothing
        committed yet, so the sentence stands for the slot's start."""
        if not self.settings.get("switch_carried_head") or self._committed or self._carried is None:
            return None
        if _header_code(self._carried) != old:
            return None
        length = min(len(self._audio), int((at + SWITCH_HEAD_PAD_SEC) * audio_mod.SAMPLING_RATE))
        if length <= 0:
            return None
        if self.settings.get("record_decodes"):
            stream.record("carried_head", slot_start=self._slot_start(), old=old,
                          head_samples=length, text=self._carried)
        return self._carried, length

    async def _tail_in_other_language(self, tail: np.ndarray, header: str) -> str | None:
        """With seg_cut_tail_alone, the audio after a <SEG> the slot would go on through, decoded
        alone as a new slot would hear it (tail_language.TailLanguage); returned when the model
        names another of the session's languages than the slot's, so the slot is cut there and
        this decode becomes the new slot's first."""
        return await self.tails.other(tail, header, self._allowed, self._tail_min_samples(),
                                      self._context, self._slot_start(),
                                      bool(self.settings.get("record_decodes")))

    async def _align_slot(self) -> list:
        """The whole decoded slot aligned to the slot's audio, once per decode."""
        key = (self._decoded, len(self._audio))
        if self._aligned is not None and self._aligned[0] == key:
            return self._aligned[1]
        header, _, body = self._decoded.rpartition(ASR_TEXT)
        language = "Korean" if "Korean" in header or not header else header.split()[-1]
        text = " ".join(body.replace(SEG, " ").split())
        units = []
        if text:
            result = await asyncio.to_thread(self.aligner.align, (self._audio, audio_mod.SAMPLING_RATE), text, language)
            units = list(result[0])
        self._aligned = (key, units)
        return units

    async def _drop_loop(self, through: str) -> tuple[str, int | None]:
        """With align_drop_loop, `through` without a repeat the model wrote with no audio under it,
        and the sample where the audio of what is kept ends (None when nothing was dropped).

        The decoded slot is aligned to its audio. A loop - "Oh, oh, oh, ..." to the token limit
        over a short shout - has words the audio has no room for: they get no length, land past
        the slot's end, or pile many letters into one instant. Real repeats ("2차 2차 2차") each
        take their own stretch of audio, so they stay; the count of repeats is never looked at.
        What was committed before stays committed."""
        if not self.settings.get("align_drop_loop") or self.aligner is None:
            return through, None
        units = await self._align_slot()
        loop = _loop_start(units, len(self._audio) / audio_mod.SAMPLING_RATE)
        if loop is None:
            return through, None
        header, tag, body = self._decoded.rpartition(ASR_TEXT)
        kept = sum(_kept_chars(u.text) for u in units[:loop])
        if kept >= _kept_chars(through.rpartition(ASR_TEXT)[2].replace(SEG, " ")):
            return through, None
        self._record_loop("commit", units, loop)
        cut = header + tag + (_prefix_kept(body, kept) if kept else "")
        if len(cut) <= len(self._committed) or not cut.startswith(self._committed):
            cut = self._committed
        end = int(units[loop - 1].end_time * audio_mod.SAMPLING_RATE) if loop else 0
        return cut, min(end, len(self._audio))

    async def _confirmed_before_loop(self, kept: str, end: int) -> tuple[str, int]:
        """With loop_cut_at_seg, what is kept before a loop cut back to its last confirmed <SEG>,
        and the sample halfway between that <SEG>'s word and the next one.

        The loop's words came after the last sentence the model closed before it, so that
        <SEG> looked confirmed (seg_min_tail_words) only because of words with no audio under
        them. Without them it is the slot's unconfirmed end, and it is heard again in the new
        slot like any other: "보입니까? <SEG> 네네네. <SEG> 네. <SEG> 네. …" over English
        "No, no, no" committed the "네네네." with the Korean slot. Unchanged when no <SEG>
        past what is committed has words after it."""
        header, tag, body = kept.rpartition(ASR_TEXT)
        need = self.settings.get("seg_min_tail_words", SEG_MIN_TAIL_WORDS)
        cut = None
        for found in re.finditer(re.escape(SEG), body):
            if len(_words(body[found.end() :])) >= need:
                cut = found.end()
        through = header + tag + body[:cut] if cut is not None else ""
        if len(through) <= len(self._committed) or not through.startswith(self._committed):
            return kept, end
        units = await self._align_slot()
        done = _kept_chars(body[:cut].replace(SEG, " "))
        count = 0
        for i, u in enumerate(units):
            count += _kept_chars(u.text)
            if count >= done:
                break
        else:
            return kept, end
        if i + 1 >= len(units):
            return kept, end
        sample = int((units[i].end_time + units[i + 1].start_time) / 2 * audio_mod.SAMPLING_RATE)
        if self.settings.get("record_decodes"):
            stream.record("loop_cut_at_seg", slot_start=self._slot_start(),
                          committed=body[:cut].rpartition(SEG)[0][-40:], held=body[cut:].strip()[:40],
                          cut=sample)
        return through, min(sample, end)

    def _record_loop(self, where: str, units: list, loop: int) -> None:
        if self.settings.get("record_decodes"):
            stream.record("loop_drop", slot_start=self._slot_start(), where=where,
                          kept=" ".join(u.text for u in units[:loop]),
                          dropped_words=len(units) - loop, first=units[loop].text[:20],
                          at=round(units[loop].start_time, 2))

    async def flush(self, reason: str, speech: Speech | None = None) -> list:
        carry = self._trim_tail(speech) if reason == "vad" else None
        if reason == "vad" and self.settings.get("flush_trim_tail") and self.silence_check is not None \
                and not self._slot_has_speech():
            out = []
        else:
            out = await self.finish(reason, speech)
        self._reset()
        if carry is not None:
            self._audio, self._undecoded = carry, len(carry)
        return out

    def _slot_has_speech(self) -> bool:
        """Whether a fresh VAD, with no memory of what came before, hears speech anywhere in the slot.
        Run before a VAD end decodes what is left: right after a loud non-speech sound the streaming
        VAD still scores its fading tail near 0.5, and decoding such a slot only yields made-up text."""
        best = self.silence_check.max_prob(self._audio)
        if self.settings.get("record_decodes"):
            stream.record("flush_speech_check", slot_start=self._slot_start(),
                          samples=len(self._audio), max_prob=round(best, 3), kept=best >= speech_check.SPEECH_PROB)
        return best >= speech_check.SPEECH_PROB

    def _trim_tail(self, speech: Speech | None) -> np.ndarray | None:
        """With flush_trim_tail (seconds), a VAD end decodes the slot only up to where the speech
        stopped plus that much, not up to the moment the VAD gave up waiting: the silence it waited
        out and whatever the next utterance had already started in it are cut off, and handed to the
        next slot instead of being thrown away.

        The VAD's times count the audio it was fed, which in a replay starts before the
        transcriber's, so the cut is measured back from the end of what the VAD has heard."""
        pad = self.settings.get("flush_trim_tail")
        if not pad or speech is None or self._vad is None:
            return None
        vad_heard = (self._vad.consumed + self._vad.buffer.size) / audio_mod.SAMPLING_RATE
        back = vad_heard - speech.ended_at + speech.silence_waited_out_sec - pad
        keep = len(self._audio) - int(round(back * audio_mod.SAMPLING_RATE))
        if back <= 0 or not 0 < keep < len(self._audio):
            return None
        carry = self._audio[keep:].copy()
        if self.settings.get("record_decodes"):
            stream.record("flush_trim", slot_start=self._slot_start(), kept=keep,
                          carried=len(carry))
        self._audio = self._audio[:keep]
        self._undecoded = len(self._audio)
        self._trimmed = len(carry)
        return carry

    async def finish(self, reason: str = "finish", speech: Speech | None = None) -> list:
        if self._undecoded:
            await self._decode()
        through, _ = await self._drop_loop(self._decoded)
        if reason != "finish":
            # A VAD end (flush) is checked over the whole slot by flush_trim_tail. Words placed by
            # the aligner are too narrow a span there: a soft "안녕" peaked at 0.18 under its words
            # and 0.375 over the slot.
            return self._commit(through, reason)
        return await self._commit_heard(through, reason)

    def resume_after_vad_end(self, heard: np.ndarray, speech: Speech) -> None:
        """Start as right after the VAD end `speech`, given the stream `heard` up to it: the slot
        holds what flush_trim_tail handed on from the slot that end closed. For a replay that
        starts at a VAD end."""
        self._audio = heard[-MAX_SLOT_SAMPLES:]
        carry = self._trim_tail(speech)
        self._reset()
        if carry is not None:
            self._audio, self._undecoded = carry, len(carry)

    def _slot_start(self) -> int:
        """Where the slot starts, in samples of the stream. Audio heard after a cut-off tail
        (flush_trim_tail) is not in the slot while it is being finished."""
        return self._heard - self._trimmed - len(self._audio)

    def _reset(self) -> None:
        self._audio = np.zeros(0, dtype=np.float32)
        self._undecoded = 0
        self._trimmed = 0
        self._decoded = ""
        self._decoded_len = 0
        self._prev = ("", 0)
        self._committed = ""
        self._held = None
        self._tail_waited = False
        self._switch_hold = None
        self._aligned = None
        self._alone_first = None
        self._carried = None
        # A new slot starts with the last committed sentences as context (context_sentences).
        keep = self.settings.get("context_sentences", 0)
        self._context = " ".join(self._recent[-keep:]) if keep else ""

    async def _decode(self) -> None:
        # Re-decodes all audio since the last reset with the committed text as a fixed prefix,
        # so the model continues after it and never rewrites what was already emitted.
        request = {
            "prompt": self.prompt(self._context) + self._committed,
            "multi_modal_data": {"audio": [self._audio]},
        }
        async for out in self.engine.generate(request, self.params, request_id=str(uuid.uuid4())):
            pass
        text = out.outputs[0].text
        if self.settings.get("record_decodes"):
            self._record_decode(text)
        if self._other_language(text):
            # The model named a language outside the session's - laughter as "language Chinese
            # 哈哈", "음" as "嗯": not speech to translate, so the decode adds nothing. Forcing
            # a session language instead made it write laughter as "Ha ha ha ..." to the token limit.
            text = ""
        self._prev = (self._decoded, self._decoded_len)
        self._decoded = self._committed + text
        self._decoded_len = len(self._audio)
        self._undecoded = 0

    def _other_language(self, text: str) -> bool:
        """With drop_other_languages, whether a slot's first decode names a language the
        session does not have."""
        if not self.settings.get("drop_other_languages") or self._committed or not self._allowed:
            return False
        named = re.match(r"language (\S+?)" + re.escape(ASR_TEXT), text)
        return bool(named) and named.group(1) != "None" and langs.norm_code(named.group(1)) not in self._allowed

    def _record_decode(self, text: str) -> None:
        # One "decode" event per model call: what the slot held, the prefix it was given and
        # the raw reply (headers and <SEG> included), so a run can be replayed without a GPU.
        stream.record(
            "decode",
            slot_start=self._slot_start(),
            slot_samples=len(self._audio),
            audio_sha1=hashlib.sha1(self._audio.tobytes()).hexdigest()[:16],
            committed=self._committed,
            context=self._context,
            output=text,
        )

    def _commit(self, through: str, reason: str) -> list:
        piece = through[len(self._committed) :]
        self._committed = through

        # Only the first piece of a stream carries the "language X<asr_text>" header.
        header, tag, text = piece.rpartition(ASR_TEXT)
        if tag:
            self._language = langs.norm_code(header.removeprefix("language ")) or self._language

        # Each <SEG>-closed piece counts as one sentence for the next slot's context.
        self._recent += [" ".join(p.split()) for p in text.split(SEG) if p.strip()]
        del self._recent[:-8]
        text = " ".join(text.replace(SEG, " ").split())
        if not text:
            return []
        return [
            Transcribed(
                original=text,
                language=self._language,
                commit_reason=reason,
                decision_audio_sec=round(self._heard / audio_mod.SAMPLING_RATE, 3),
                committed_elapsed_sec=round(timing.elapsed() or 0.0, 4),
            )
        ]


def _loop_start(units: list, slot_sec: float) -> int | None:
    """The first aligned unit of a repeat with no audio under it (see LOOP_ZERO_RUN), or None."""
    run = 0
    for i, u in enumerate(units):
        dur = u.end_time - u.start_time
        if u.start_time > slot_sec + 0.05 or _kept_chars(u.text) / max(dur, LOOP_ZERO_SEC) >= LOOP_CHARS_PER_SEC:
            return i - run
        run = run + 1 if dur < LOOP_ZERO_SEC else 0
        if run >= LOOP_ZERO_RUN:
            return i - run + 1
    return None


def _prefix_kept(body: str, n: int) -> str:
    """The start of decoded `body` that holds its first `n` aligner-kept characters, with the
    punctuation right after them; <SEG> marks are not counted."""
    count, i = 0, 0
    while i < len(body):
        if body.startswith(SEG, i):
            i += len(SEG)
            continue
        ch = body[i]
        i += 1
        if ch == "'" or unicodedata.category(ch)[0] in "LN":
            count += 1
            if count == n:
                while i < len(body) and not body.startswith(SEG, i) and not body[i].isspace() \
                        and not (body[i] == "'" or unicodedata.category(body[i])[0] in "LN"):
                    i += 1
                return body[:i]
    return body


def _seg_counts(body: str) -> list[int]:
    """For each <SEG> in decoded `body`, how many aligner-kept characters come before it."""
    counts, done = [], 0
    for piece in body.split(SEG)[:-1]:
        done += _kept_chars(piece)
        counts.append(done)
    return counts


def _kept_chars(text: str) -> int:
    """How many characters of `text` the forced aligner keeps (letters, digits, apostrophes)."""
    return sum(1 for ch in text if ch == "'" or unicodedata.category(ch)[0] in "LN")


async def load_aligner(name: str):
    import torch
    from qwen_asr import Qwen3ForcedAligner

    return Qwen3ForcedAligner.from_pretrained(name, dtype=torch.bfloat16, device_map="cuda")


def _words(text: str) -> list[str]:
    """The words of a piece of decoded text, without language headers, <SEG> and punctuation."""
    text = re.sub(r"language \S*" + re.escape(ASR_TEXT), " ", text).replace(SEG, " ")
    return [w for w in (re.sub(r"[^\w]", "", t.lower()) for t in text.split()) if w]
