"""로컬 번역 백엔드 (NLLB-200 / MADLAD-400).

Google Translate 경로는 API 키가 없으면 무료 gtx 엔드포인트로 떨어지고, 호출이
몰리면 429 로 막혀 번역이 빈 채로 나간다. 이 모듈은 외부 호출 없이 로컬 GPU/CPU
에서 번역해 그 의존을 없앤다.

서버에서 ``--local-translation`` 으로 켜고, ``--local-translation-model`` 로 모델을
고른다. 이름에 ``madlad`` 가 들어가면 MADLAD, 아니면 NLLB 로 취급한다.

RTX 4090 실측 (num_beams=4, 시연 문장 9개):

===================================  ==========  ======  ==================================
모델                                 지연 중앙값  GPU     비고
===================================  ==========  ======  ==================================
facebook/nllb-200-distilled-600M     54ms        1.2GB   doorbell 을 놓치고 "문벨" 로 옮긴다
facebook/nllb-200-distilled-1.3B     91ms        2.6GB   doorbell 은 살리나 여전히 "문벨"
google/madlad400-3b-mt               195ms       ~6GB    "초인종". 문장이 가장 자연스럽다
===================================  ==========  ======  ==================================

MADLAD 를 쓰려면 ASR 쪽 ``--gpu-memory-utilization`` 을 낮춰 자리를 비워야 한다.
0.42 면 ASR 이 12GB 를 쓰고(KV 캐시 4.88GB, 45,696 토큰) 12.5GB 가 남는다.
"""

from __future__ import annotations

import asyncio
import re
import threading
from contextvars import ContextVar
from typing import Optional

from core.utils import logging

logger = logging.getLogger(__name__)

_given_up: ContextVar[threading.Event | None] = ContextVar("given_up", default=None)

DEFAULT_MODEL = "facebook/nllb-200-distilled-600M"

# 앱 언어 코드 -> NLLB FLORES-200 코드
LANG_CODE_TO_FLORES = {
    "en": "eng_Latn",
    "ko": "kor_Hang",
    "ja": "jpn_Jpan",
    "zh": "zho_Hans",
    "es": "spa_Latn",
    "fr": "fra_Latn",
    "de": "deu_Latn",
    "ar": "arb_Arab",
    "pt": "por_Latn",
    "it": "ita_Latn",
    "ru": "rus_Cyrl",
    "vi": "vie_Latn",
    "th": "tha_Thai",
    "id": "ind_Latn",
    "hi": "hin_Deva",
    "tr": "tur_Latn",
    "nl": "nld_Latn",
    "pl": "pol_Latn",
    "sv": "swe_Latn",
    "da": "dan_Latn",
    "fi": "fin_Latn",
    "cs": "ces_Latn",
    "el": "ell_Grek",
    "ro": "ron_Latn",
    "hu": "hun_Latn",
    "fa": "pes_Arab",
    "ms": "zsm_Latn",
    "tl": "tgl_Latn",
    "mk": "mkd_Cyrl",
}

_HANGUL = re.compile(r"[가-힣ᄀ-ᇿ]")
_KANA = re.compile(r"[぀-ヿ]")
_HAN = re.compile(r"[一-鿿]")
_CYRILLIC = re.compile(r"[Ѐ-ӿ]")
_ARABIC = re.compile(r"[؀-ۿ]")


_LATIN = re.compile(r"[A-Za-z]")
_EN_WORD = re.compile(r"[A-Za-z]*[a-z][A-Za-z']*")


def _needs_mixed_translation(text: str, target_code: str) -> bool:
    if target_code == "ko":
        return bool(_KANA.search(text) or _HAN.search(text) or len(_EN_WORD.findall(text)) >= 3)
    if target_code == "en":
        return bool(_HANGUL.search(text) or _KANA.search(text) or _HAN.search(text))
    return False


def guess_lang_code(text: str) -> str:
    """문자 종류로 소스 언어를 추정한다.

    ASR 이 언어를 알려주므로 보통은 쓰이지 않는다. 언어 정보가 비어 왔을 때의
    마지막 수단이고, 혼합 스크립트 문장에서는 문자 비중이 가장 큰 쪽을 고른다.
    """
    counts = {
        "ko": len(_HANGUL.findall(text)) * 2,
        "ja": len(_KANA.findall(text)) * 2,
        "zh": len(_HAN.findall(text)) * 2,
        "ru": len(_CYRILLIC.findall(text)),
        "ar": len(_ARABIC.findall(text)),
        "en": len(_LATIN.findall(text)),
    }
    if counts["ja"] > 0:
        counts["ja"] += counts["zh"]
        counts["zh"] = 0
    best = max(counts, key=counts.get)
    return best if counts[best] > 0 else "en"


class _Seq2SeqTranslator:
    """로컬 seq2seq 번역기 공통부.

    generate 는 GPU 를 점유하므로 락으로 한 번에 하나만 돌린다. 호출은
    ``asyncio.to_thread`` 로 넘겨 이벤트 루프를 막지 않는다.

    num_beams 와 no_repeat_ngram_size 기본값의 근거:

    - greedy(num_beams=1) 는 짧은 문장에서 EOS 를 일찍 내고 오역한다. 실측::

          ヘブライ人一家はほとんど都会で暮らしていました。
            beams=1 -> "이 두 사람은"                         (끊기고 오역)
            beams=4 -> "히브리 가족들은 대부분 도시에 살고 있었습니다."

      비용은 45ms -> 60ms 로, 파이프라인 전체 지연에서 무시할 수준이다.
      min_new_tokens 로 길이를 강제하는 건 해법이 아니다 — 헛소리를 이어 붙인다.

    - no_repeat_ngram_size 는 반복 루프를 막는다. 짧고 반복적인 입력에서 터진다::

          "아니, 아니."  ->  "No, no, no, no, no, ..." 가 상한까지 이어졌다.
          3 을 주면      ->  "No, no, not at all."

      정당한 반복은 살아남는다("네 네 네." -> "Yeah, yeah, yeah.").
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: Optional[str] = None,
        max_new_tokens: int = 200,
        num_beams: int = 4,
        no_repeat_ngram_size: int = 3,
    ):
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.num_beams = num_beams
        self.no_repeat_ngram_size = no_repeat_ngram_size
        self._device = device
        self._tokenizer = None
        self._model = None
        self._lock = threading.Lock()
        self._load_lock = threading.Lock()
        self._context_warned = False

    # ── 로딩 ──────────────────────────────────────────────────────────────────
    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._load_lock:
            if self._model is not None:
                return
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            device = self._device
            if device is None:
                device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.float16 if device.startswith("cuda") else torch.float32
            logger.info(f"[local-translate] loading {self.model_name} on {device} ({dtype})")
            tok = AutoTokenizer.from_pretrained(self.model_name)
            model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name, dtype=dtype)
            model.to(device)
            model.eval()
            self._tokenizer, self._model, self._device = tok, model, device
            logger.info("[local-translate] ready")

    def load(self) -> None:
        """서버 기동 시 미리 로드해 첫 번역의 지연을 없앤다."""
        self._ensure_loaded()

    # ── 서브클래스가 채우는 부분 ────────────────────────────────────────────────
    def _build_input(self, text: str, target_code: str, source_code: str):
        """(모델에 넣을 문자열, generate 에 더할 인자) 를 돌려준다.

        지원하지 않는 언어쌍이면 None 을, 번역이 필요 없으면 (None, None) 대신
        _translate_sync 쪽에서 걸러지도록 각 구현이 알아서 처리한다.
        """
        raise NotImplementedError

    # ── 번역 ──────────────────────────────────────────────────────────────────
    def _translate_sync(self, text: str, target_code: str, source_code: str) -> str:
        self._ensure_loaded()
        if source_code and source_code == target_code:
            return text
        import torch

        with self._lock:
            tok, model = self._tokenizer, self._model
            # 입력 구성은 락 안에서 한다. NLLB 는 토크나이저의 src_lang 을 바꾸는데,
            # 락 밖에서 바꾸면 다른 호출이 그 사이에 tokenize 해 언어가 섞인다.
            built = self._build_input(text, target_code, source_code)
            if built is None:
                logger.warning(
                    f"[local-translate] 지원하지 않는 언어쌍 {source_code}->{target_code}"
                )
                return ""
            model_input, extra = built
            encoded = tok(model_input, return_tensors="pt", truncation=True, max_length=512)
            n_in = encoded["input_ids"].shape[1]
            inputs = {k: v.to(self._device) for k, v in encoded.items()}
            # 출력 길이를 입력에 비례해 묶는다. 반복이 새어 나가도 상한까지 가지 않는다.
            max_new = min(self.max_new_tokens, max(24, n_in * 3))
            with torch.inference_mode():
                out = model.generate(
                    **inputs,
                    max_new_tokens=max_new,
                    num_beams=self.num_beams,
                    no_repeat_ngram_size=self.no_repeat_ngram_size,
                    **extra,
                )
            return tok.batch_decode(out, skip_special_tokens=True)[0].strip()

    async def translate(
        self,
        text: str,
        target_code: str,
        source_code: Optional[str] = None,
        context: Optional[list] = None,
    ) -> tuple[str, str]:
        """(번역문, 소스 언어 코드) 를 돌려준다. Google 경로와 반환 형태를 맞췄다.

        ``context`` 는 받되 쓰지 않는다. 이 백엔드는 문장 단위 모델이라 문맥을 넣을
        자리가 없고, 이어붙여 넣으면 번역이 망가진다(LLMTranslator 주석의 실측 참고).
        조용히 버리면 문맥이 반영되는 줄 알기 쉬우므로 한 번은 알린다.
        """
        if not text.strip() or not target_code:
            return "", ""
        if context and not self._context_warned:
            self._context_warned = True
            logger.warning(
                f"[local-translate] {self.model_name} 은 문맥을 쓸 수 없어 무시한다 — "
                "문맥이 필요하면 LLM 백엔드(예: Qwen/Qwen3-4B-Instruct-2507)를 쓸 것"
            )
        explicit_src = (source_code or "").strip()
        src = explicit_src or guess_lang_code(text)
        if not explicit_src and src == target_code and _needs_mixed_translation(text, target_code):
            src = "en" if target_code == "ko" else "ko"
        try:
            translated = await asyncio.to_thread(self._translate_sync, text, target_code, src)
        except Exception as e:
            logger.warning(f"[local-translate] failed: {e!r}")
            return "", src
        return translated, src


class NLLBTranslator(_Seq2SeqTranslator):
    """NLLB-200. 소스 언어를 토크나이저에 지정하고 타깃을 강제 BOS 로 준다."""

    def _build_input(self, text: str, target_code: str, source_code: str):
        src = LANG_CODE_TO_FLORES.get(source_code)
        tgt = LANG_CODE_TO_FLORES.get(target_code)
        if not src or not tgt:
            return None
        self._tokenizer.src_lang = src  # _translate_sync 의 락 안에서만 불린다
        return text, {"forced_bos_token_id": self._tokenizer.convert_tokens_to_ids(tgt)}


class MADLADTranslator(_Seq2SeqTranslator):
    """MADLAD-400. 타깃 언어를 입력 앞에 ``<2xx>`` 토큰으로 붙인다.

    소스 언어는 지정하지 않는다(모델이 알아서 본다). 그래서 ASR 이 언어를 잘못
    감지해도 NLLB 만큼 크게 망가지지 않는다.
    """

    def _build_input(self, text: str, target_code: str, source_code: str):
        tag = f"<2{target_code}>"
        if self._tokenizer.convert_tokens_to_ids(tag) == self._tokenizer.unk_token_id:
            return None
        return f"{tag} {text}", {}


class LLMTranslator:
    """지시형 LLM 을 번역기로 쓴다. **앞 문장을 문맥으로 받을 수 있는 유일한 백엔드다.**

    seq2seq 번역기(NLLB·MADLAD)는 문맥을 받는 자리가 없다. 서버의 ``--google-context``
    가 쓰는 이어붙이기(앞 문장들을 줄바꿈으로 붙여 한 번에 번역하고 마지막 줄만 취함)를
    로컬 모델에 얹어 봤지만 둘 다 실패했다 — Google 이 줄바꿈을 보존해 주기 때문에
    되는 트릭이지 일반적으로 통하는 게 아니다. 실측(대화 20건):

    - NLLB-1.3B: 줄 수 불일치 16/16. 문맥이 1줄일 땐 현재 문장을 빼먹고 문맥 문장만
      돌려줬고, 3줄일 땐 전부 한 줄로 합쳐 "마지막 줄"이 문맥 덩어리 전체가 됐다.
    - MADLAD-3B: 번역 대신 영어 잡음을 뱉고 지연이 2.4초까지 늘었다.

    그래서 문맥이 필요하면 LLM 을 쓴다. Qwen3-4B-Instruct 4bit 를 5개 언어 병렬
    대화셋(600 방향쌍, COMET-DA)으로 잰 결과:

    ====== ========= ============== ==========
    문맥    COMET-DA  문맥 없음 대비  지연 p50
    ====== ========= ============== ==========
    0턴     0.8827    —              170ms
    1턴     0.8903    +0.0076        170ms
    2턴     0.8899    +0.0073        167ms
    3턴     0.8899    +0.0072        170ms
    4턴     0.8890    +0.0063        170ms
    ====== ========= ============== ==========

    **이득은 1턴에서 포화한다.** 2턴 이상은 더 얻는 게 없다(95% CI 가 겹친다). 그래서
    ``context_window`` 기본값이 1이다. 지연은 문맥 깊이와 무관하다 — 프롬프트가 76에서
    99 토큰으로 늘어도 생성 시간이 지배해서 묻힌다(16턴/266토큰에서도 193ms).

    이득은 타깃이 영어일 때 가장 크다(+0.019~0.022). 한국어·일본어·중국어가 비워 둔
    주어와 목적어를 영어는 반드시 채워야 하는데 그 답이 앞 턴에만 있기 때문이다.
    ko/ja/zh 타깃은 +0.002~0.004 로 미미하다.

    VRAM 은 4bit 로 약 3.3GiB 다. 단 **카드가 비어 있을 때 올리면 4.4GiB 를 예약한다** —
    캐싱 할당자가 여유가 많으면 더 잡아 둔다. ASR 서버들이 자리를 잡은 뒤에 띄우고
    ``PYTORCH_ALLOC_CONF=expandable_segments:True`` 를 주는 편이 안전하다.
    """

    DEFAULT_LLM = "Qwen/Qwen3-4B-Instruct-2507"
    # 번역 서버가 /health 로 문맥 사용 여부를 알린다. 문맥을 넣을 자리가 없는 서브클래스는 끈다.
    SUPPORTS_CONTEXT = True
    LANG_NAME = {
        "en": "English",
        "ko": "Korean",
        "ja": "Japanese",
        "zh": "Chinese",
        "es": "Spanish",
        "fr": "French",
        "de": "German",
        "pt": "Portuguese",
        "it": "Italian",
        "ru": "Russian",
        "vi": "Vietnamese",
        "th": "Thai",
        "id": "Indonesian",
        "hi": "Hindi",
        "ar": "Arabic",
        "tr": "Turkish",
        "nl": "Dutch",
        "pl": "Polish",
    }
    # **현재 줄을 명시적으로 표시해야 한다.** 앞 발화를 그냥 붙여 두고 "마지막 줄만
    # 옮겨라" 라고 하면, 현재 줄이 ASR 잡음일 때 모델이 문맥 줄을 대신 옮긴다.
    # 실측: 문맥 없이 '메야무 다니엘 이뚜?' → 'Maya Daniel I-tzu?' 로 맞게 나오는데,
    # 앞 발화 '마이 나이미스 다현정.' 을 문맥으로 주면 'Mai Naimi Dae Hyunjeong?'
    # (= 앞 문장의 번역) 이 나왔다. 줄 수 검사로는 못 잡는다 — 한 줄이라서다.
    SYSTEM = (
        "You are a translation engine for a live conversation. The earlier turns are "
        "context only: never translate them, and never repeat their translation. Use "
        "them only to resolve pronouns, omitted subjects, gender agreement and "
        "politeness level in the CURRENT line. Translate the CURRENT line and nothing "
        "else, even if it looks garbled or incomplete. Output only that translation, "
        "with no explanation and no quotes."
    )

    def __init__(
        self,
        model_name: str = DEFAULT_LLM,
        device: Optional[str] = None,
        quant: str = "4bit",
        max_new_tokens: int = 200,
        context_window: int = 1,
        num_beams: int = 1,  # noqa: ARG002 — seq2seq 쪽과 인자 형태를 맞추기 위해 받는다
        **_ignored,
    ):
        self.model_name = model_name
        self.quant = quant
        self.max_new_tokens = max_new_tokens
        self.context_window = context_window
        self._device = device
        self._tokenizer = None
        self._model = None
        self._lock = threading.Lock()
        self._load_lock = threading.Lock()

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._load_lock:
            if self._model is not None:
                return
            import gc

            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            device = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
            logger.info(f"[local-translate] loading {self.model_name} on {device} ({self.quant})")
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            if self.quant in ("4bit", "8bit") and device.startswith("cuda"):
                from transformers import BitsAndBytesConfig

                if self.quant == "4bit":
                    qc = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_compute_dtype=torch.bfloat16,
                        bnb_4bit_use_double_quant=True,
                    )
                else:
                    qc = BitsAndBytesConfig(load_in_8bit=True)
                model = AutoModelForCausalLM.from_pretrained(
                    self.model_name, quantization_config=qc, device_map=device, dtype=torch.bfloat16
                )
            else:
                if device.startswith("cuda"):
                    dtype = torch.bfloat16 if self.quant == "bf16" else torch.float16
                else:
                    dtype = torch.bfloat16 if self.quant == "bf16" else torch.float32
                model = AutoModelForCausalLM.from_pretrained(self.model_name, dtype=dtype)
                model.to(device)
            model.eval()
            self._model, self._device = model, device
            # 로딩 중 잡았다 놓은 블록을 반납한다. nvidia-smi 는 예약만 해 둔 것도
            # 사용량으로 보고하므로, 안 부르면 실제보다 1GiB 가까이 크게 잡힌다.
            gc.collect()
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
            logger.info("[local-translate] ready")

    def load(self) -> None:
        """서버 기동 시 미리 로드해 첫 번역의 지연을 없앤다."""
        self._ensure_loaded()

    def _name(self, code: str) -> str:
        return self.LANG_NAME.get(code, code)

    def _context_block(self, context: list, target_code: str) -> str:
        # 문맥 항목은 원문 문자열이거나 {text, lang, translation} 딕셔너리다. 딕셔너리는
        # 프록시가 화자·언어 무관하게 시간순으로 모은 앞 턴이라 언어를 같이 적고,
        # 번역이 있으면 함께 보여 용어(pastel=케이크)와 격식의 기준점으로 삼는다.
        lines = []
        for c in context:
            if isinstance(c, dict):
                lang = self._name(c.get("lang") or "") or "unknown language"
                line = f"- [{lang}] {c.get('text', '')}"
                tr = c.get("translation")
                if tr:
                    line += f"  →  [{self._name(target_code)}] {tr}"
                lines.append(line)
            else:
                lines.append(f"- {c}")
        return "\n".join(lines)

    def _messages(
        self,
        text: str,
        target_code: str,
        source_code: str,
        context: Optional[list] = None,
        *,
        topic: str = "",
        glossary: Optional[list[str] | tuple[str, ...]] = None,
    ) -> list[dict]:
        """chat template 에 넣을 메시지. 모델마다 지시문 형식이 달라 서브클래스가 바꾼다."""
        parts: list[str] = []
        if topic:
            parts.append(f"Conversation topic: {topic}")
        if glossary:
            parts.append(
                "Preferred terms and names (use these spellings when phonetically similar): "
                + ", ".join(glossary)
            )
        if context:
            ctx_block = self._context_block(context, target_code)
            parts.append(
                f"Earlier turns of the conversation, oldest first (context only — they may "
                f"be other speakers and other languages; do NOT translate these, do NOT "
                f"repeat their translation):\n{ctx_block}"
            )
            parts.append(
                f"Translate ONLY the line below, which is in {self._name(source_code)}, into "
                f"{self._name(target_code)}. It may be garbled or incomplete — translate it "
                f"as it is, do not replace it with anything from the context.\n\n{text}"
            )
        else:
            parts.append(
                f"Translate the following {self._name(source_code)} sentence into "
                f"{self._name(target_code)}.\n\n{text}"
            )
        return [{"role": "system", "content": self.SYSTEM}, {"role": "user", "content": "\n\n".join(parts)}]

    def _build_prompt(
        self,
        text: str,
        target_code: str,
        source_code: str,
        context: Optional[list] = None,
        *,
        topic: str = "",
        glossary: Optional[list[str] | tuple[str, ...]] = None,
    ) -> str:
        tok = self._tokenizer
        if topic or glossary:
            msgs = self._messages(text, target_code, source_code, context, topic=topic, glossary=glossary)
        else:
            msgs = self._messages(text, target_code, source_code, context)
        try:
            return tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def _translate_sync(
        self,
        text: str,
        target_code: str,
        source_code: str,
        context: Optional[list] = None,
        prefix: str = "",
        topic: str = "",
        glossary: Optional[list[str] | tuple[str, ...]] = None,
        on_delta=None,
    ) -> str:
        self._ensure_loaded()
        if source_code and source_code == target_code:
            if prefix:
                return text[len(prefix) :].lstrip() if text.startswith(prefix) else ""
            return text
        import torch

        with self._lock:
            tok, model = self._tokenizer, self._model
            prompt = self._build_prompt(text, target_code, source_code, context, topic=topic, glossary=glossary)
            if prefix:
                prompt = prompt + prefix
            enc = tok(
                prompt,
                return_tensors="pt",
                add_special_tokens=False,
                return_token_type_ids=False,
            )
            n_prompt = enc["input_ids"].shape[1]
            enc = {k: v.to(self._device) for k, v in enc.items()}
            with torch.inference_mode():
                out = model.generate(
                    **enc,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    num_beams=1,
                    pad_token_id=tok.eos_token_id,
                )
            s = tok.decode(out[0][n_prompt:], skip_special_tokens=True).strip()
        if "</think>" in s:
            s = s.split("</think>")[-1].strip()
        if prefix:
            return s.strip()
        s = s.strip()
        if len(s) >= 2 and s[0] == '"' and s[-1] == '"' and s[1:-1].count('"') % 2 == 0:
            s = s[1:-1].strip()
        # 문맥 줄의 `원문 → 번역` 꼴을 흉내 내 `Eso primero? → 어서, 좋아해요?` 처럼
        # 원문을 앞에 달고 나오는 일이 있다(잡음 입력에서 실측). 화살표 뒤만 남긴다.
        if "→" in s:
            s = s.split("→")[-1].strip()
        s = re.sub(r"^\[[A-Za-z ]+\]\s*", "", s)
        # 지시를 어기고 문맥까지 통째로 옮겨 오면 줄이 여러 개가 된다. 문맥 줄 꼴
        # (`- [Korean] …`, `… → …`)을 걷어내고 가장 긴 줄을 현재 발화의 번역으로 본다.
        # 종전에는 마지막 줄을 골랐는데, 긴 영어 문장 뒤에 `Thank you.` 같은 인사를
        # 한 줄 더 붙이는 일이 있어 그 인사만 남았다.
        raw_lines = [ln for ln in s.split("\n") if ln.strip()]
        if len(raw_lines) > 1:
            logger.info("[local-translate] multi-line output: %r", logging.said(s))
        lines = [
            ln.strip(" -")
            for ln in raw_lines
            if not ln.lstrip().startswith("- [") and "→" not in ln
        ]
        return max(lines, key=len) if lines else s

    @staticmethod
    def _is_fragment(text: str) -> bool:
        """문장 부호로 끝나지 않으면 문장 도중에 잘린 절로 본다."""
        return not re.search(r"[.!?。？！]\s*[\"'」』)]*\s*$", text.strip())

    async def translate(
        self,
        text: str,
        target_code: str,
        source_code: Optional[str] = None,
        context: Optional[list] = None,
        prefix: str = "",
        topic: str = "",
        glossary: Optional[list[str] | tuple[str, ...]] = None,
        on_delta=None,
    ) -> tuple[str, str]:
        """(번역문, 소스 언어 코드). ``context`` 는 앞 발화 원문 리스트(오래된 것부터)."""
        if not text.strip() or not target_code:
            return "", ""
        explicit_src = (source_code or "").strip()
        src = explicit_src or guess_lang_code(text)
        if not explicit_src and src == target_code and _needs_mixed_translation(text, target_code):
            src = "en" if target_code == "ko" else "ko"
        ctx = list(context or [])[-self.context_window :] if self.context_window else []
        if ctx and self._is_fragment(text):
            ctx = []
        delta_cb = None
        if on_delta is not None:
            loop = asyncio.get_running_loop()
            delta_cb = lambda s: loop.call_soon_threadsafe(on_delta, s)
        given_up = threading.Event()
        _given_up.set(given_up)
        try:
            extra_kw: dict = {}
            if prefix:
                extra_kw["prefix"] = prefix
            if topic:
                extra_kw["topic"] = topic
            if glossary:
                extra_kw["glossary"] = glossary
            if delta_cb is not None:
                extra_kw["on_delta"] = delta_cb
            if extra_kw:
                translated = await asyncio.to_thread(
                    self._translate_sync, text, target_code, src, ctx, **extra_kw
                )
            else:
                translated = await asyncio.to_thread(
                    self._translate_sync, text, target_code, src, ctx
                )
            if not prefix and ctx and len(text) > 30 and len(translated) < 0.3 * len(text):
                logger.info(
                    "[local-translate] suspiciously short with context (%r for %d chars); retrying without",
                    logging.said(translated),
                    len(text),
                )
                retry_kw: dict = {}
                if topic:
                    retry_kw["topic"] = topic
                if glossary:
                    retry_kw["glossary"] = glossary
                if retry_kw:
                    translated = await asyncio.to_thread(
                        self._translate_sync, text, target_code, src, [], **retry_kw
                    )
                else:
                    translated = await asyncio.to_thread(
                        self._translate_sync, text, target_code, src, []
                    )
        except Exception as e:
            logger.warning(f"[local-translate] failed: {e!r}")
            return "", src
        finally:
            given_up.set()
        return translated, src


class TranslateGemmaTranslator(LLMTranslator):
    """google/translategemma-*. 번역 지시문은 모델의 chat template 이 직접 만든다.

    템플릿은 system 역할을 받지 않고(첫 메시지가 user 가 아니면 예외를 던진다), user
    메시지는 ``{type, source_lang_code, target_lang_code, text}`` 한 항목짜리 리스트여야
    한다. LLMTranslator 의 SYSTEM 과 문맥 블록을 넣을 자리가 없으므로 문맥은 받되 버리고
    한 번 알린다(seq2seq 백엔드와 같은 처리). 언어 코드는 템플릿의 표에 있는 것만 된다 —
    앱이 쓰는 두 글자 코드(ko, en, ja, zh, es …)는 전부 들어 있다.
    """

    SUPPORTS_CONTEXT = False
    _context_warned = False

    def _messages(
        self, text: str, target_code: str, source_code: str, context: Optional[list] = None
    ) -> list[dict]:
        return [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "source_lang_code": source_code,
                        "target_lang_code": target_code,
                        "text": text,
                    }
                ],
            }
        ]

    async def translate(
        self,
        text: str,
        target_code: str,
        source_code: Optional[str] = None,
        context: Optional[list] = None,
    ) -> tuple[str, str]:
        if context and not self._context_warned:
            self._context_warned = True
            logger.warning(
                f"[local-translate] {self.model_name} 의 chat template 에는 문맥을 넣을 자리가 "
                "없어 무시한다"
            )
        return await super().translate(text, target_code, source_code, context=None)


class HyMTTranslator(LLMTranslator):
    """tencent/Hy-MT2-*. 모델 카드의 지시문을 그대로 쓴다.

    system prompt 가 없는 모델이라(카드: "our models do not have a default system_prompt")
    지시문 전체가 user 메시지 하나다. 카드는 같은 지시문의 중국어판과 영어판을 나란히
    싣는데, 여기서는 영어판을 쓴다 — 언어 이름도 영어로 적어야 한다. 문맥은 카드의
    ``[Background Information]`` 지시문에 앞 턴을 넣어 전한다.
    """

    PROMPT = (
        "Translate the following text into {target}. Note that you should only output "
        "the translated result without any additional explanation:\n\n{text}"
    )
    CONTEXT_PROMPT = (
        "[Background Information]\n{background}\n\n"
        "Please translate the following text into {target}, taking the provided "
        "background information into consideration.\n\n[Source Text]\n{text}"
    )

    def _messages(
        self,
        text: str,
        target_code: str,
        source_code: str,
        context: Optional[list] = None,
        *,
        topic: str = "",
        glossary: Optional[list[str] | tuple[str, ...]] = None,
    ) -> list[dict]:
        target = self._name(target_code)
        bg_parts: list[str] = []
        if topic:
            bg_parts.append(f"Conversation topic: {topic}")
        if glossary:
            bg_parts.append(
                "Preferred terms and names (use these spellings when phonetically similar): "
                + ", ".join(glossary)
            )
        if context:
            bg_parts.append(self._context_block(context, target_code))
        if bg_parts:
            content = self.CONTEXT_PROMPT.format(
                background="\n".join(bg_parts), target=target, text=text
            )
        else:
            content = self.PROMPT.format(target=target, text=text)
        return [{"role": "user", "content": content}]

    def _ensure_loaded(self) -> None:
        if self.quant not in ("fast_fp8", "cpu_q4"):
            super()._ensure_loaded()
            return
        if getattr(self, "_fast_engine", None) is not None or self._model is not None:
            return
        if self.quant == "cpu_q4":
            with self._load_lock:
                if getattr(self, "_fast_engine", None) is None:
                    from .cpu_hymt import CpuHyMTEngine

                    self._use_engine(CpuHyMTEngine(self.model_name), "cpu")
            return
        import torch

        device = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        from .fast_hymt import has_fp8_tensor_cores

        if not device.startswith("cuda") or not has_fp8_tensor_cores(device):
            super()._ensure_loaded()
            return
        with self._load_lock:
            if getattr(self, "_fast_engine", None) is not None or self._model is not None:
                return
            from .fast_hymt import FastHyMTEngine

            logger.info(f"[local-translate] loading {self.model_name} on {device} (fast_fp8)")
            self._use_engine(FastHyMTEngine(self.model_name, device=device), device)
            logger.info("[local-translate] ready (fast_fp8)")

    def _use_engine(self, engine, device: str) -> None:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(self.model_name)
        eos_ids = {tok.eos_token_id} if tok.eos_token_id is not None else set()
        for marker in ("<｜hy_end▁of▁sentence｜>", "<｜hy_EOT｜>"):
            tid = tok.convert_tokens_to_ids(marker)
            if tid is not None and tid != tok.unk_token_id:
                eos_ids.add(tid)
        self._tokenizer = tok
        self._eos_ids = eos_ids
        self._fast_engine = engine
        self._model = engine
        self._device = device

    def _translate_sync(
        self,
        text: str,
        target_code: str,
        source_code: str,
        context: Optional[list] = None,
        prefix: str = "",
        topic: str = "",
        glossary: Optional[list[str] | tuple[str, ...]] = None,
        on_delta=None,
    ) -> str:
        if self.quant not in ("fast_fp8", "cpu_q4"):
            return super()._translate_sync(
                text, target_code, source_code, context, prefix, topic, glossary, on_delta
            )
        self._ensure_loaded()
        if getattr(self, "_fast_engine", None) is None:
            return super()._translate_sync(
                text, target_code, source_code, context, prefix, topic, glossary, on_delta
            )
        if source_code and source_code == target_code:
            if prefix:
                return text[len(prefix) :].lstrip() if text.startswith(prefix) else ""
            return text
        given_up = _given_up.get()
        with self._lock:
            if given_up is not None and given_up.is_set():
                return ""
            tok = self._tokenizer
            prompt = self._build_prompt(
                text, target_code, source_code, context, topic=topic, glossary=glossary
            )
            if prefix:
                prompt = prompt + prefix
            prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
            on_token = None
            if on_delta is not None:
                think_prefixes = ("<", "<t", "<th", "<thi", "<thin", "<think")

                def on_token(ids: list[int]) -> None:
                    partial = tok.decode(ids, skip_special_tokens=True)
                    if partial.endswith("\ufffd"):
                        return
                    if partial.count("<think>") > partial.count("</think>"):
                        return
                    if "</think>" in partial:
                        partial = partial.split("</think>")[-1]
                    tail = partial.rstrip()
                    if any(tail.endswith(p) for p in think_prefixes):
                        return
                    partial = partial.strip()
                    if partial:
                        on_delta(partial)
            gen_ids = self._fast_engine.generate(
                prompt_ids,
                self.max_new_tokens,
                self._eos_ids,
                on_token=on_token,
                given_up=given_up,
                target_lang=target_code,
            )
            s = tok.decode(gen_ids, skip_special_tokens=True).strip()
        if "</think>" in s:
            s = s.split("</think>")[-1].strip()
        if prefix:
            return s.strip()
        s = s.strip()
        if len(s) >= 2 and s[0] == '"' and s[-1] == '"' and s[1:-1].count('"') % 2 == 0:
            s = s[1:-1].strip()
        if "→" in s:
            s = s.split("→")[-1].strip()
        s = re.sub(r"^\[[A-Za-z ]+\]\s*", "", s)
        raw_lines = [ln for ln in s.split("\n") if ln.strip()]
        lines = [
            ln.strip(" -")
            for ln in raw_lines
            if not ln.lstrip().startswith("- [") and "→" not in ln
        ]
        return max(lines, key=len) if lines else s


def make_translator(model_name: str = DEFAULT_MODEL, **kwargs):
    """모델 이름으로 백엔드를 고른다.

    이름에 ``madlad`` 가 들어가면 MADLAD, ``translategemma`` 와 ``hy-mt`` 는 각자 정해진
    지시문 형식을 쓰는 전용 클래스, 그 밖에 지시형 LLM 으로 보이면 LLMTranslator,
    나머지는 NLLB 로 친다. LLM 만 문맥을 쓸 수 있다(LLMTranslator 주석 참고).
    """
    lowered = model_name.lower()
    if "madlad" in lowered:
        return MADLADTranslator(model_name=model_name, **_seq2seq_kwargs(kwargs))
    # 아래 일반 LLM 판정보다 먼저 봐야 한다. translategemma 는 이름에 gemma·-it 가 있어
    # LLMTranslator 로 가는데, 그 system 메시지를 템플릿이 예외로 거절한다. hy-mt 는 어느
    # 키워드에도 안 걸려 NLLB 로 떨어진다.
    if "translategemma" in lowered:
        return TranslateGemmaTranslator(model_name=model_name, **kwargs)
    if "hy-mt" in lowered:
        return HyMTTranslator(model_name=model_name, **kwargs)
    if any(k in lowered for k in ("qwen", "instruct", "gemma", "llama", "mistral", "-it")):
        return LLMTranslator(model_name=model_name, **kwargs)
    return NLLBTranslator(model_name=model_name, **_seq2seq_kwargs(kwargs))


def _seq2seq_kwargs(kwargs: dict) -> dict:
    """seq2seq 번역기가 모르는 LLM 전용 인자를 걷어낸다."""
    return {k: v for k, v in kwargs.items() if k not in ("quant", "context_window")}
