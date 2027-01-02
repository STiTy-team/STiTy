import difflib
import re

from .quality_gate import norm_token
from core.utils import turns

CLAUSE_END = re.compile(r"(?:(?<!\.\.)\.|[,;:?!。？！])$")
SENTENCE_END = re.compile(rf"(?:{turns.FULL_STOP}|[?!。？！])$")
UNFINISHED_ELLIPSIS = ("...", "…", "—", "--")
FILLER_ONLY_WORDS = frozenset(
    {"um", "uh", "er", "erm", "hm", "hmm", "ah", "oh", "yeah", "어", "음", "아", "응"}
)
EN_PERIOD_ABBREV = frozenset(
    {"mr", "mrs", "ms", "dr", "jr", "sr", "st", "prof", "etc", "vs", "no", "fig", "inc", "ltd"}
)
EN_PLAIN_PERIOD_WORD = re.compile(r"^([A-Za-z][A-Za-z'-]*)\.$")
HANGUL_CHAR = re.compile(r"[\uac00-\ud7a3]")
ASCII_LETTER = re.compile(r"[A-Za-z]")
KO_SAFE_CLAUSE_END = re.compile(
    r"(?:는데|거든요|잖아요|니까|지만|면서|다가|거든|잖아|래서|라서|거나|고서|해서"
    r"|아서|어서|돼서|려서|줘서|와서|가서|봐서"
    r"|으면|다면|시면|하면|되면|보면|오면|나면|주면)[,;:]*$"
)
KO_CLAUSE_EXCLUDE = re.compile(
    r"(?:^어서$|대해서|통해서|위해서|그래서|따라서|비해서|관해서|인해서|의해서"
    r"|관련해서|비롯해서|근거해서|바탕해서|기인해서|한해서|제외해서|향해서|감안해서|비교해서|더불어서|말미암아서"
    r"|보고서|참고서|신고서|경고서|권고서|공고서|광고서|투고서|예고서|원고서|허가서|인가서|평가서|추가서"
    r"|바다가|베란다가|캐나다가|판다가|수다가|사이다가|소다가"
    r"|편지만|반지만|바지만|휴지만|강아지만|아버지만|어머니지만|언니지만|아기지만|잡지만|토지만|용지만|표지만|의지만)[,;:]*$"
)
KO_NDE_EXCLUDE = re.compile(r"(?:^그런데$|가운데|군데)[,;:]*$")
KO_NUMBER_WORD = re.compile(
    r"(?:열흘|하루|이틀|사흘|나흘|닷새|엿새|이레|여드레|아흐레|하나|둘|셋|넷|다섯|여섯|일곱|여덟|아홉|열|스물|서른|마흔|쉰|백|천|만|\d)"
)
EN_FILLER_COMMA = frozenset(
    {"so", "well", "uh", "um", "like", "okay", "ok", "yeah", "yes", "right", "know", "mean"}
)
PENDING_HOLDBACK_WORDS = 1
VAD_EARLY_SILENCE_SEC = 0.25
DANGLING_TAIL = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "because", "but", "by",
        "can", "could", "did", "do", "does", "for", "from", "had", "has",
        "have", "he", "her", "his", "how", "i", "if", "in", "into", "is",
        "it", "its", "just", "like", "my", "no", "not", "of", "on", "or",
        "our", "really", "she", "should", "so", "that", "the", "their",
        "they", "this", "to", "very", "was", "we", "were", "what", "when",
        "where", "which", "while", "who", "will", "with", "would", "you",
        "your", "그", "이", "저", "더", "좀", "잘", "안", "못", "매우",
        "정말", "아주", "너무", "그리고", "하지만", "그러나", "그래서",
        "또는", "및", "약", "한",
    }
)


def bare_words(text: str) -> list[str]:
    return [tok for tok in (norm_token(w) for w in text.split()) if tok]


def same_utterance(a: str, b: str) -> bool:
    if not a or not b:
        return False
    if a.strip() == b.strip():
        return True
    if any(ch.isdigit() for ch in a) or any(ch.isdigit() for ch in b):
        return False
    ba, bb = bare_words(a), bare_words(b)
    return bool(ba) and ba == bb and (a.rstrip().endswith(("?", "？")) == b.rstrip().endswith(("?", "？")))


def share_words(a: str, b: str) -> bool:
    first, second = (bare_words(turns.UNSPACED.sub(r" \g<0> ", text)) for text in (a, b))
    return not set(first).isdisjoint(second)


def draft_source(confirmed: str, pending: str, min_commit_words: int) -> str:
    sure, unsure = confirmed.split(), pending.split()
    words = sure + unsure
    for i, word in enumerate(words):
        if i + 1 >= min_commit_words and SENTENCE_END.search(word):
            return " ".join(words[: i + 1])
    return " ".join(sure + unsure[: max(0, len(unsure) - PENDING_HOLDBACK_WORDS)])


def is_korean_nde_clause(word: str) -> bool:
    stem = word.rstrip(",;:")
    if len(stem) < 3 or not stem.endswith("데") or KO_NDE_EXCLUDE.search(stem):
        return False
    prev = stem[-2]
    return "\uac00" <= prev <= "\ud7a3" and (ord(prev) - 0xAC00) % 28 == 4


def find_safe_clause_cut(words: list[str], min_words: int, already_cut: int = 0) -> int:
    if min_words <= 0 or len(words) < max(min_words, already_cut) + 1:
        return 0
    best = 0
    for i in range(max(min_words, already_cut + 1) - 1, len(words) - 1):
        w = words[i]
        if SENTENCE_END.search(w):
            return 0
        if (KO_SAFE_CLAUSE_END.search(w) or is_korean_nde_clause(w)) and not KO_CLAUSE_EXCLUDE.search(w):
            best = i + 1
        elif w.endswith(",") and ASCII_LETTER.search(w) and not HANGUL_CHAR.search(w):
            if norm_token(w) not in EN_FILLER_COMMA:
                best = i + 1
    return best


def has_unstable_number_tail(text: str) -> bool:
    tail = text.split()[-2:]
    return any(KO_NUMBER_WORD.search(w) for w in tail)


def lcp_length(drafts: list[list[str]]) -> int:
    if not drafts:
        return 0
    limit = min(len(d) for d in drafts)
    n = 0
    while n < limit:
        first = norm_token(drafts[0][n])
        if all(
            (norm_token(d[n]) == first if first else d[n] == drafts[0][n]) for d in drafts[1:]
        ):
            n += 1
        else:
            break
    return n


def is_broken_early_piece(tokens: list[str]) -> bool:
    if not tokens:
        return True
    if tokens[-1].endswith(UNFINISHED_ELLIPSIS):
        return True
    if len(tokens) <= 3:
        bare = [norm_token(t) for t in tokens]
        if all(not b or b in FILLER_ONLY_WORDS for b in bare):
            return True
    return False


def soften_unfinished_period(tokens: list[str], open_src: str, target_lang: str) -> list[str]:
    if not tokens or (target_lang and target_lang != "en"):
        return tokens
    if SENTENCE_END.search(open_src):
        return tokens
    last = tokens[-1]
    m = EN_PLAIN_PERIOD_WORD.match(last)
    if m and len(m.group(1)) >= 2 and m.group(1).lower() not in EN_PERIOD_ABBREV:
        return [*tokens[:-1], f"{m.group(1)},"]
    return tokens


def next_commit_tokens(
    drafts: list[list[str]],
    spoken: list[str],
    *,
    agree_k: int,
    mask_k: int,
    min_emit: int,
    clause_snap: bool = False,
    tail_mask: bool = False,
    max_wait_words: int = 0,
) -> list[str]:
    if len(drafts) < agree_k:
        return []
    window = drafts[-agree_k:]
    latest = window[-1]
    lcp = lcp_length(window)
    safe_len = min(lcp, len(latest) - mask_k) if tail_mask else lcp - mask_k
    if safe_len < len(spoken) + min_emit:
        return []
    for i, tok in enumerate(spoken):
        if norm_token(latest[i]) != norm_token(tok):
            return []
    if clause_snap:
        ends = [
            i + 1
            for i in range(len(spoken), safe_len)
            if CLAUSE_END.search(latest[i])
        ]
        if ends:
            safe_len = ends[-1]
        elif max_wait_words > 0 and safe_len - len(spoken) >= max_wait_words:
            while safe_len > len(spoken) + min_emit and norm_token(latest[safe_len - 1]) in DANGLING_TAIL:
                safe_len -= 1
            if norm_token(latest[safe_len - 1]) in DANGLING_TAIL:
                return []
        else:
            return []
        if safe_len < len(spoken) + min_emit:
            return []
    piece = latest[len(spoken) : safe_len]
    if is_broken_early_piece(piece):
        return []
    return piece


def align_unspoken_suffix(spoken: list[str], final: list[str]) -> list[str]:
    if not spoken:
        return final
    if not final:
        return []
    sn = [norm_token(t) for t in spoken]
    fn = [norm_token(t) for t in final]
    if len(fn) >= len(sn) and fn[: len(sn)] == sn:
        return final[len(sn) :]
    limit = min(len(fn), int(len(sn) * 1.5) + 4)
    blocks = [
        b
        for b in difflib.SequenceMatcher(None, sn, fn[:limit], autojunk=False).get_matching_blocks()
        if b.size >= 2 or (b.size == 1 and b.a == 0 and b.b == 0)
    ]
    if blocks:
        best = max(blocks, key=lambda b: (b.a + b.size, b.size))
        return final[best.b + best.size :]
    if len(final) <= len(spoken):
        return []
    return final[len(spoken) :]


class CommitController:
    def __init__(self, settings: dict):
        self.settings = settings
        self.reset()

    def reset(self) -> None:
        self.last_src = ""
        self.last_src_words = 0
        self.last_draft_text = ""
        self.last_draft_lang = ""
        self.drafts: list[list[str]] = []
        self.spoken_tokens: list[str] = []
        self.early_emitted_src = ""
        self.clause_emitted_words = 0
        self.seen_clause_src = ""
        self.seen_clause_step = -1
        self.held = False
        self.tried_numbers: dict[float, set[str]] = {}

    def forget_draft(self) -> None:
        self.last_src = ""
        self.last_src_words = 0
        self.last_draft_text = ""
        self.drafts = []
        self.seen_clause_src = ""
        self.seen_clause_step = -1
        self.held = False

    def reconcile_early_commit(self, final_original: str) -> str:
        if not self.early_emitted_src or not final_original.strip():
            return "translate"
        orig_b = bare_words(final_original)
        early_b = bare_words(self.early_emitted_src)
        if orig_b == early_b:
            return "skip_exact"
        is_strict_append = len(orig_b) > len(early_b) and orig_b[: len(early_b)] == early_b
        if not is_strict_append and len(orig_b) <= len(early_b) + 1:
            ratio = difflib.SequenceMatcher(None, early_b, orig_b, autojunk=False).ratio()
            if ratio >= 0.70:
                return "skip_close"
        return "extend"

    def emit_cached_clause(self, open_src: str, clause_cut: int, *, target_lang: str = "") -> list[str]:
        if (
            clause_cut <= self.clause_emitted_words
            or not self.last_draft_text
            or self.held
            or has_unstable_number_tail(open_src)
        ):
            return []
        force_prefix = self.settings.get("force_prefix", False)
        draft_tokens = self.last_draft_text.split()
        new_tokens = draft_tokens if force_prefix else align_unspoken_suffix(self.spoken_tokens, draft_tokens)
        if turns.word_count(" ".join(new_tokens)) < 2 or is_broken_early_piece(new_tokens):
            return []
        new_tokens = soften_unfinished_period(new_tokens, open_src, target_lang)
        self.spoken_tokens.extend(new_tokens)
        self.drafts = []
        self.last_draft_text = ""
        self.clause_emitted_words = max(self.clause_emitted_words, clause_cut)
        return new_tokens

    def evaluate_draft(
        self,
        open_src: str,
        n_words: int,
        draft_text: str,
        lang: str,
        *,
        clause_cut: int = 0,
        hold: bool = False,
        target_lang: str = "",
    ) -> tuple[list[str], str]:
        self.last_src = open_src
        self.last_src_words = n_words
        self.last_draft_text = draft_text.strip()
        self.last_draft_lang = lang
        self.held = hold
        if not self.last_draft_text:
            return [], ""
        force_prefix = self.settings.get("force_prefix", False)
        draft_tokens = self.last_draft_text.split()
        if hold:
            tail = draft_tokens if force_prefix else align_unspoken_suffix(self.spoken_tokens, draft_tokens)
            return [], " ".join(tail)
        if clause_cut > 0 and not has_unstable_number_tail(open_src):
            new_tokens = draft_tokens if force_prefix else align_unspoken_suffix(self.spoken_tokens, draft_tokens)
            if turns.word_count(" ".join(new_tokens)) >= 2 and not is_broken_early_piece(new_tokens):
                new_tokens = soften_unfinished_period(new_tokens, open_src, target_lang)
                self.spoken_tokens.extend(new_tokens)
                self.drafts = []
                self.last_draft_text = ""
                self.clause_emitted_words = max(self.clause_emitted_words, clause_cut)
                return new_tokens, ""
        if self.settings.get("guard_ko_numbers", False) and has_unstable_number_tail(open_src):
            return [], self.last_draft_text
        agree_k = self.settings.get("agree_k", 2)
        self.drafts = (self.drafts + [draft_tokens])[-agree_k:]
        new_tokens = next_commit_tokens(
            self.drafts,
            [] if force_prefix else self.spoken_tokens,
            agree_k=agree_k,
            mask_k=self.settings.get("mask_k", 2),
            min_emit=self.settings.get("min_emit_words", 2),
            clause_snap=self.settings.get("clause_snap", False),
            tail_mask=self.settings.get("tail_mask", False),
            max_wait_words=self.settings.get("max_wait_words", 0),
        )
        if not new_tokens:
            tail = draft_tokens if force_prefix else align_unspoken_suffix(self.spoken_tokens, draft_tokens)
            return [], " ".join(tail)
        cut = len(new_tokens)
        new_tokens = soften_unfinished_period(new_tokens, open_src, target_lang)
        self.spoken_tokens.extend(new_tokens)
        if force_prefix:
            self.drafts = [d[cut:] for d in self.drafts if len(d) >= cut]
            self.last_draft_text = " ".join(draft_tokens[cut:])
            return new_tokens, self.last_draft_text
        tail = align_unspoken_suffix(self.spoken_tokens, draft_tokens)
        return new_tokens, " ".join(tail)
