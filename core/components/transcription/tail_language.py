"""Hearing the audio after a <SEG> alone, to see whether the language changes there.

A zero slot is decoded under the header language the model chose when the slot started. When the
speaker switches language with no pause, the model keeps that header and writes the new language
under it ("language English ... got lunch. <SEG> 아, 됐어요."). The audio language timeline sees
the switch only about 2 s later. Decoding the audio after a <SEG> alone, as a new slot would hear
it, asks the model itself: when it names another of the session's languages, the slot is cut at
that <SEG>.

Two transcriber settings use this:
- seg_cut_tail_alone: the <SEG> the slot would go on through with no pause after it.
- seg_tail_alone_each: every earlier <SEG> in what is about to be committed, first to last.

On the zero v2 northstar bench, the model decoding the tail alone named the right language at 12
of 13 switches and another language at 2 of 68 points where the language went on (one of them
Chinese, which is not a session language).
"""

import re
import time
import uuid

import numpy as np

from core.utils import langs, stream

from .zero_qwen3 import ASR_TEXT


def header_code(decoded: str) -> str:
    """The language code a decode's header names ("" for none, or "None")."""
    named = re.match(r"language (\S+?)" + re.escape(ASR_TEXT), decoded or "")
    return langs.norm_code(named.group(1)) if named else ""


class TailLanguage:
    """Decodes a tail alone on the transcriber's engine and says whether its language differs."""

    def __init__(self, engine, prompt, params) -> None:
        self.engine, self.prompt, self.params = engine, prompt, params

    async def other(
        self,
        tail: np.ndarray,
        header: str,
        allowed: list[str],
        min_samples: int,
        context: str = "",
        slot_start: int | None = None,
        record: bool = False,
    ) -> str | None:
        """The decode of `tail` alone when the model names another of the `allowed` languages
        than the one `header` ("language English") names, else None. Tails shorter than
        `min_samples` are not decoded."""
        if len(tail) < min_samples or not allowed:
            return None
        slot = langs.norm_code(header.split()[-1]) if header.strip() else ""
        started = time.perf_counter()
        request = {"prompt": self.prompt(context), "multi_modal_data": {"audio": [tail]}}
        async for out in self.engine.generate(request, self.params, request_id=str(uuid.uuid4())):
            pass
        text = out.outputs[0].text
        alone = header_code(text)
        switched = bool(alone) and alone in allowed and alone != slot
        if record:
            stream.record("tail_language", slot_start=slot_start, slot_language=slot,
                          tail_samples=len(tail), output=text, switched=switched,
                          dur=round(time.perf_counter() - started, 4))
        return text if switched else None

    async def first_other(
        self,
        audio: np.ndarray,
        samples: list[int],
        header: str,
        allowed: list[str],
        min_samples: int,
        context: str = "",
        slot_start: int | None = None,
        record: bool = False,
    ) -> tuple[int, str] | None:
        """The first of `samples` (where a <SEG> ends, halfway to the next word), in order, whose
        following audio decoded alone is in another language: (its position in `samples`, the
        decode). None when no tail switches."""
        for k, sample in enumerate(samples):
            text = await self.other(audio[sample:], header, allowed, min_samples, context,
                                    slot_start, record)
            if text is not None:
                return k, text
        return None
