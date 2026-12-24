# Improving the text translation step (Korean <-> English, live, noisy, short spoken lines)

Researched 2026-12-25. Web research only; nothing was run on our data. "Cited Findings" = what a source states. Most papers were read in full text; these were seen only as search excerpts and should be opened before quoting: Folkbench, Fireworks, the Mercury 2 summary, arXiv 2502.11115, the LFM2 v8 card mirror, Korpora, kosp2e. "Inferences" = our reading. "Gaps" = not found or not verified. Prices and model versions change quickly.

## Which options look most worth trying first?

### Takeaway
Two free checks come first: thinking must be off, and the hosted model changed silently on 2026-12-14. After that, the best-supported new ideas are (a) passing the previous draft plus a "still speaking / finished" flag, (b) a specialised ~1 GB local translation model as fallback, (c) using the audio, not the text, to decide "question or statement" in Korean, and (d) context or a second opinion only on lines that need it.

### Cited Findings
- `deepseek-flash` now points to DeepSeek-V4.1-Flash-1214; earlier silent upgrades were 09-10 and 10-17, with unchanged model name — [DeepSeek changelog](https://api-docs.deepseek.com/updates)
- Thinking is ON by default (effort `high`); it is disabled with `{"thinking": {"type": "disabled"}}` — [DeepSeek thinking guide](https://api-docs.deepseek.com/guides/thinking_mode)
- In non-thinking mode `top_p` is fixed at 1.0 for `deepseek-flash` and the user value is ignored — [DeepSeek thinking guide](https://api-docs.deepseek.com/guides/thinking_mode)
- Peak price is double the off-peak price, at 01:00-04:00 and 06:00-10:00 UTC on weekdays. Off-peak per 1M tokens: $0.15 input, $0.003 cached input, $0.60 output — [DeepSeek pricing](https://api-docs.deepseek.com/quick_start/pricing)

### Inferences
Ranked shortlist (our judgement; effort is relative):

| # | Idea | Attacks | Effort | Evidence | How it differs from what was ruled out |
|---|---|---|---|---|---|
| 1 | Confirm thinking is off; log the returned model version per run; do not compare runs across 2026-12-14 | wait, evaluation noise | very low | strong (vendor docs) | hygiene, not tried per brief |
| 2 | Give the model its last draft + state flag ("in progress" / "finished"), ask for smallest edit | draft stability, wait at the cut | low | medium (one community model card, plus re-translation papers) | not "denser drafting"; changes what each draft sees |
| 3 | Force the agreed draft prefix as an assistant prefill on the final request | output time at the cut | low | medium (feature exists; gain unmeasured) | uses drafts already made |
| 4 | Local Hy-MT 1.8B (0.46-1.35 GB file) as offline fallback | API failure, cost | medium | medium (no Korean-only scores) | new component |
| 5 | Pitch at the end of the line -> "question / statement" tag to the translator | questions without marks | medium | medium-strong for the problem (Korean study), weak for this fix | audio feature, not text |
| 6 | Previous turn only if the line is short/ambiguous (gate), instead of always | dropped subjects, short replies | low | medium | selective, not "more turns" |
| 7 | Name list matched by sound; insert only 1-2 close hits | proper names | medium | medium (ASR evidence, not MT) | a gated version of the rejected full glossary |
| 8 | Explicit speech-level line in the prompt (e.g. "polite -yo style to a stranger") | into-Korean tone | very low | mixed, see below | one fixed fact, not a memo |
| 9 | LLM judge offline on error-free / not, beside COMET | small, noisy evaluation | low | strong (WMT26) | evaluation, not runtime |
| 10 | LoRA on a 1.8B model with streaming + ASR-noise examples | everything local | high | one public recipe | last resort per preferences |

- Peak hours are 10:00-13:00 and 15:00-19:00 Korean time on weekdays, so benchmark runs in the evening or at weekends cost half.
- Cost scale: ~300 input + 30 output tokens is about $0.00006 off-peak without caching, i.e. roughly 16,000 calls per $1.

### Gaps
- None of these were tested on our scenes. The brief does not say whether thinking is already off.

## Translating noisy ASR output: when do correction, confidence, phonetic hints and multiple hypotheses help or hurt?

### Takeaway
Large LLMs already absorb much ASR noise while translating. A separate correction step helps only with a strong model and correctable errors; small models make things worse. Confidence is best used to decide *whether* to touch a line, not as decoration in the prompt. Direct evidence for Korean-English *translation* is missing.

### Cited Findings
**Correct first, then translate**
- LLM post-correction before translation (English to Spanish/Ukrainian/Khmer, 2026): Qwen3 and a 70B LLaMA helped; a 7B OLMo raised word error in every dataset (+0.97 to +3.47 points) — [AMTA 2026](https://aclanthology.org/2026.amta-research.3.pdf)
- Same paper, simulated regular errors: Spanish XCOMET .9275 uncorrected -> .9632 corrected (clean text .9690). With heavily broken speech the gain was tiny: .7677 -> .7739 (clean .9388) — [AMTA 2026](https://aclanthology.org/2026.amta-research.3.pdf)
- Large pretrained models are much more robust to synthetic noise than classic translation models; correction pipelines help on synthetic noise but less on real social-media text, and "may introduce errors as well as fixing them" — [Peters & Martins, arXiv 2403.03923](https://arxiv.org/pdf/2403.03923)
- Llama-3 repaired ASR errors during translation that NLLB-200 did not (shown by examples, not a rate) — [arXiv 2406.13476](https://arxiv.org/pdf/2406.13476)
- Refining transcript and translation jointly improved results with in-context learning and with finetuning on MuST-C and CoVoST 2 — [arXiv 2501.15090](https://arxiv.org/pdf/2501.15090)

**Confidence**
- Without filtering, an LLM risks damaging correct transcripts; confidence filtering helped mainly weaker recognizers, with "little room" for strong ones — [Naderi et al., Interspeech 2024](https://arxiv.org/pdf/2407.21414)
- Word confidence embedded in prompts gave 10% and 47% relative WER reduction over naive correction, but only after finetuning LLaMA 3.1, and on impaired speech — [arXiv 2509.25048](https://arxiv.org/pdf/2509.25048)

**Phonetic hints**
- Text-only correction tends to over-correct; adding the pronunciation of the best hypothesis plus n-best gave the best WER/CER in English and Japanese (finetuned) — [Hitachi, arXiv 2505.17410](https://arxiv.org/pdf/2505.17410)

**Several hypotheses**
- Feeding several ASR candidates to translation helped a *trained* mBART model, and only with word alignment between candidates; plain averaging struggled to pick the right word — [arXiv 2502.00377](https://arxiv.org/pdf/2502.00377)

**Korean and speech specifics**
- In Korean, single-character ASR errors are a salient source of meaning loss, because many Sino-Korean morphemes are one syllable; relative damage was similar across LLMs, i.e. a better LLM did not recover the lost information (question answering, synthetic speech) — [arXiv 2605.17443](https://arxiv.org/pdf/2605.17443)
- Across 16 benchmarks, cascades (recognizer + LLM) remain the most reliable speech translation design overall, though recent speech LLMs match or beat them in some settings — [Hearing to Translate, TACL 2026](https://aclanthology.org/2026.tacl-1.89.pdf)

### Inferences
- The failed n-best-in-prompt test fits the literature: published gains needed training or alignment.
- A different version worth one test: *one* alternative word at *one* low-confidence spot, e.g. "word X may be Y (sounds alike)", and only when the two differ in meaning. Expected gain is small.
- Avoid a separate correction call: it adds a round trip, and a small local corrector is the case shown to hurt. If tried, use a single instruction: "the line comes from a recognizer; if a word makes no sense, translate the similar-sounding word that does; never add content".
- Since damage happens at recognition, translation prompt work has a ceiling. Measure it cheaply: translate the *reference* transcripts and compare COMET with the current score. The gap is the most any noise handling could win.

### Gaps
- No study found that tests confidence marks or Korean phonetic hints (Hangul or romanised) in a translation prompt without finetuning.

## Korean-specific problems and conversation context: what helps without harm?

### Takeaway
Context gives small average gains and can hurt models not trained for it. It pays off on ambiguous lines, so gate it. Korean statement/question ambiguity is partly unsolvable from text: it is in the pitch.

### Cited Findings
**How much context helps**
- Korean-English customer chat, with vs without two recent turns + summary: COMET into Korean .916 vs .910, into English .893 vs .889 — [DeepText Lab, WMT24](https://arxiv.org/pdf/2410.16775)
- Adding context at inference to a model not trained for it *lowered* COMET: 93.54 -> 92.73 (from English), 92.80 -> 91.21 (into English); training with context recovered it (93.63 / 93.01) — [TowerChat, arXiv 2412.04205](https://arxiv.org/pdf/2412.04205)
- The same authors suggest applying context only when estimated quality without it is below a threshold; left as future work — [TowerChat](https://arxiv.org/pdf/2412.04205)
- WMT24 chat task: context from previous turns almost always improved quality across submissions; translation quality fell over successive turns for most systems — [WMT24 chat findings](https://arxiv.org/pdf/2410.11624)
- For *evaluation*, context helped on short and ambiguous sentences but hurt on sentences without discourse phenomena — [arXiv 2403.08314](https://arxiv.org/pdf/2403.08314)

**Dropped subjects, idioms**
- 600-item Korean-to-English test, human scores out of 3 (GPT-4o): dropped subjects/objects 2.37 zero-shot -> 2.68 with step-by-step prompting; idioms 2.60 -> 2.76; slang 2.59 -> 2.58. Automatic metrics showed almost no difference — [COLING 2025](https://aclanthology.org/2025.coling-main.110.pdf)

**Speech levels**
- Agreement with human politeness choices when translating into Korean: instruction-tuned LLMs 71.8% -> 81.1% once the addressee is stated; translation-tuned LLMs 60.7% -> 66.7%; they overuse polite forms. Only 90 sentences — [IAAI 2026](https://aclanthology.org/2026.iaai-1.3.pdf)
- Contradicting signal: in an English-to-Korean game suite, adding speaker/relationship metadata lowered scores for 19 of 27 systems (tone mismatch 34.6%, meaning errors 32.5% of deductions). GPT-OSS-120B was unaffected (+0.015), the 20B version dropped (-0.418) — [KUEST, WMT26](https://aclanthology.org/2026.wmt-main.86.pdf)

**Particles and endings**
- On 3,536 Korean-to-English items, systems usually keep the core message but drop evidential and auxiliary meanings and flatten particles into plain "even" — [Lost in Morphology, WMT26](https://aclanthology.org/2026.wmt-main.89.pdf)

**Questions without marks**
- Korean phrases with 누가/뭐/어디-type words can be a statement, yes/no question or wh-question, separated only by prosody. Direct speech translation beat cascades by 12.9% accuracy on ambiguous cases. Punctuation helped cascades but was not sufficient — [Zhou et al., Findings of EACL 2024](https://arxiv.org/pdf/2402.00632)

**Hallucination on fragments**
- General-purpose LLMs are far more prone than dedicated translation systems to adding or detaching content, especially with truncated input and input that contains instructions — [WMT26 General MT findings](https://aclanthology.org/2026.wmt-main.48.pdf)

### Inferences
- **Gate for context:** attach the previous turn only if the line has under ~4 words, is a bare reply (네, 아니, 그래요, yes, right), or is Korean with no visible subject. Otherwise send the line alone. This tests whether the current always-on single turn costs quality on self-contained lines.
- **Bare replies:** a small fixed table (네 / 아니요 / 맞아요 / 그래요?) would remove the API wait. Danger: 네 can mean "yes", "I see" or "pardon?"; a reply to a negative question flips yes/no in English. Use the table only when the previous line is not a negative question.
- **Dropped subject:** do not ask for visible reasoning (latency). One-line rule: "if the subject is missing, infer I/you from the ending; questions default to 'you', statements to 'I'; if unclear, use a neutral wording". Untested.
- **Speech level:** the two studies conflict. State one simple fact and keep it fixed per conversation, so tone stays consistent; do not pass rich persona data.
- **Speaker roles:** with one microphone, roles come from diarisation or language. In two-language conversation the language itself is a free role signal (Korean line -> Korean speaker).
- **Rising-pitch tag:** compute pitch slope over the last ~300 ms and pass "(rising intonation)" only on lines ending in ambiguous -요/-어/-지. CPU-only and cheap.
- COMET will likely miss gains here, since the COLING study found automatic metrics blind to them. Use a small hand-made contrastive set.

### Gaps
- No Korean study of entity memory or retrieved context in live conversation found. No measured results for bare replies, or for Korean numbers (만/억 units, native vs Sino-Korean counts).

## Terminology and names

### Takeaway
Retrieve a few terms that *sound* close; do not send a whole glossary and do not force terms in decoding. Finding the entity is the bottleneck, not translating it.

### Cited Findings
- Apple: detect a name, fetch similar-sounding entries from a personal list, give only those to the LLM: up to 30.2% lower WER and 73.6% lower name error. This is speech *recognition* for a voice assistant, not translation — [arXiv 2409.15353](https://arxiv.org/pdf/2409.15353)
- IWSLT 2026 context track: word boosting in ASR plus retrieval of pre-translated examples gave one team (MLLP-VRAIN, the largest gain) an average +2.75 COMET across three directions — [IWSLT 2026 findings](https://aclanthology.org/2026.iwslt-1.39.pdf). In that team's paper, more than two retrieved examples did not help further and could degrade through irrelevant hits — [MLLP-VRAIN](https://aclanthology.org/2026.iwslt-1.24.pdf)
- WMT25 terminology (one participant's system, English to German/Spanish/Russian): letting the LLM handle terms flexibly gave higher quality than strict enforcement — [DuTerm, arXiv 2511.07461](https://arxiv.org/html/2511.07461v1)
- Entity-aware MT task (10 targets incl. Korean): entity detection is the critical bottleneck, best entity score 89.1 with gold entity information vs 77.1 end-to-end — [SemEval-2025 Task 2](https://aclanthology.org/2025.semeval-1.326.pdf)
- For English-to-Korean entities, COMET can look excellent while names are wrong: COMET ~.91-.92 with entity accuracy only .33-.48 for LLMs — [Team ACK, arXiv 2504.20451](https://arxiv.org/pdf/2504.20451)

### Inferences
- **Sound-gated glossary** (differs from the rejected full glossary): convert user terms and recognised words to Hangul letters (jamo) or phonemes, take edit distance, insert at most two entries above a strict threshold. On most lines the prompt stays unchanged, so the harm seen before should mostly vanish.
- **Name memory:** once a name is confirmed, keep its chosen spelling and reuse it. Store only `Hangul = Latin` pairs, not a summary.
- **Unknown Korean names:** ask for romanisation, never translation by meaning. The official Revised Romanization often differs from how people spell themselves (이 -> Lee, not I), so a user-provided spelling must win.
- Add an entity-accuracy count to evaluation; COMET will not show this.

### Gaps
- No Korean result for phonetic retrieval in translation. DeepSeek offers no documented token-level constrained decoding in the pages read, only JSON output.

## Latency: hosting, caching, prefill, speculation, prediction of the ending

### Takeaway
For ~20-40 output tokens, first-token time and network dominate, so a 1,000+ tokens/s provider helps less than it sounds. Prompt caching saves money more than time here. The confirmation wait (~1.4 s) is larger than anything available inside translation.

### Cited Findings
**Providers**
- Groq lists gpt-oss-120b at 500 tok/s ($0.33/$0.71 per 1M), gpt-oss-20b at 1,000 tok/s, Qwen3.8-27B (preview) at 450 tok/s ($0.80/$4.00) — [Groq models](https://console.groq.com/docs/models)
- Cerebras lists gpt-oss-120b ~3,000 tok/s, Qwen 3.8 27B ~1,850 tok/s, Inkling 2 Small ~1,500 tok/s (preview) — [Cerebras models](https://inference-docs.cerebras.ai/models/overview)
- Quality warning, WMT26 human ranking English-to-Korean: Gemini 3.1 Pro 83.5, GPT-5.5 80.9, Gemma 4 31B 76.2, DeepSeek V4 Pro 74.4, Google Translate 63.5, Gemma 4 4B 60.9, Qwen 3.6 27B 55.8, GPT-OSS-120B 54.6, GPT-OSS-20B 52.0 — [WMT26 findings](https://aclanthology.org/2026.wmt-main.48.pdf)
- Vendor claims for V4.1 Flash: Inference.net reports 138 ms median first token and 149 tok/s on its own traffic (region, prompt size not given) — [Inference.net](https://inference.net/blog/benchmarking-deepseek-v4-1-flash-kimi-k3-serverless-inference.md); Fireworks claims 1,200+ tok/s "Ultra-fast" — [Fireworks](https://fireworks.ai/blog/ultra-fast-now-generally-available/)
- Mercury 2 (a diffusion LLM, which refines all tokens in parallel): vendor figures of 1,009 tok/s and 1.7 s end-to-end; no translation results found — [NYU Shanghai RITS summary](https://rits.shanghai.nyu.edu/ai/inception-launches-mercury-2-diffusion-powered-reasoning-at-1000-tokens-per-second/)

**Caching**
- DeepSeek caching is automatic and best-effort, needs a full match of a stored prefix unit, and building a cache "takes seconds"; the page claims no speed gain — [DeepSeek caching](https://api-docs.deepseek.com/guides/kv_cache)
- Groq caches only the gpt-oss models, from 128-1,024 tokens minimum depending on model — [Groq caching](https://console.groq.com/docs/prompt-caching)

**Prefill and reuse of drafts**
- DeepSeek supports forcing the start of the answer (last message `assistant` with `prefix: true`, base URL `/beta`) — [DeepSeek prefix completion](https://api-docs.deepseek.com/guides/chat_prefix_completion)
- Fixing the start of the answer ("response priming") gave small but consistent BLEU gains in simultaneous translation — [arXiv 2406.13476](https://arxiv.org/pdf/2406.13476)
- Self-speculative decoding: use the previous translation as a draft, check it in one pass, regenerate from the first difference. 1.3-1.7x faster at equal COMET, no training; needs control of the decoder (tested in llama.cpp) — [Zoom, arXiv 2509.21740](https://arxiv.org/pdf/2509.21740)
- Too strong a bias to the old draft collapses quality (COMET .882 -> .742) — [arXiv 2509.21740](https://arxiv.org/pdf/2509.21740)
- OpenAI "Predicted Outputs" is a dead end: supported models shut down 2027-01-14 — [OpenAI docs](https://developers.openai.com/api/docs/guides/predicted-outputs)
- Majority agreement among candidates (RALCP) releases text sooner than strict common prefix — [arXiv 2309.06706](https://arxiv.org/pdf/2309.06706)

**Predicting the ending**
- Letting an LLM guess several continuations, translating each and keeping the majority: up to +5 BLEU at the same 3-word delay; but it sometimes invents content (predicted "September 1" for "September 27") — [TAF, arXiv 2410.22499](https://arxiv.org/pdf/2410.22499)

**Tail latency**
- One vendor-style study (108k probes): sending a backup request at the 85th-percentile wait cut p99 by ~73% for ~15% more requests — [Folkbench](https://dev.to/folkbench/tail-latency-as-a-first-class-api-metric-9mc)

### Inferences
- **Do not move to gpt-oss on Groq/Cerebras for speed:** human ranking into Korean is ~20 points below DeepSeek V4 Pro. Caveat: we use V4.1 *Flash*, which was not in that ranking.
- **Prefill:** at the cut, prefill with the part on which drafts agree and generate only the rest. Risk: Korean and English word order differ, so an early prefix can be wrong; release the prefill if the source changed before the cut.
- **Safe use of ending prediction:** never show predicted text. Use it only to warm the request: guess the likely final ending, translate in advance, and use the result only if the confirmed line matches exactly. Best for predictable Korean endings (-습니다, -거든요). Only 25 of 81 lines wait today (~0.5 s each), so the average ceiling is about 0.15 s per line.
- **Caching:** prompts of a few hundred tokens with drafts under a second apart will rarely gain time. Keep fixed text first anyway for cost.
- Free latency checks: one kept-open connection, streaming on, a short `max_tokens`, and first-token time logged per provider from Korea.

### Gaps
- Independent non-thinking first-token times for V4.1 Flash were not obtained. Artificial Analysis' "non-reasoning" provider URL actually showed the *Max-thinking* figures (5.9 s and up), so those must not be quoted for our use. OpenRouter's public endpoint data returned no latency values.
- No first-token measurements from Korea found.

## A small local model (~1 GB or CPU) as fallback

### Takeaway
Hy-MT3-1.8B (Nov 2026, Apache-2.0) is the strongest candidate on size, licence and published scores, and a community version is already tuned for live subtitles. Its quality on Korean conversation is unproven.

### Cited Findings
| Model | File size | Licence | Published quality |
|---|---|---|---|
| Hy-MT3-1.8B | [Q4 1,348 MB](https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF) | Apache-2.0 | WMT26 70.6 vs DeepSeek-V4.1-Flash 83.7, Microsoft 66.5 ([report](https://arxiv.org/pdf/2611.27673)) |
| Hy-MT2-1.8B 1.25-bit | [462 MB](https://huggingface.co/tencent/Hy-MT2-1.8B-1.25Bit-GGUF) | Apache-2.0 | full-precision model 53.6 on the same scale ([report](https://arxiv.org/pdf/2611.27673)) |
| Hy-MT2-1.8B 2-bit | [601 MB](https://huggingface.co/tencent/Hy-MT2-1.8B-2Bit-GGUF) | Apache-2.0 | as above |
| LFM2-1.2B KO-EN v8 | [Q4 731 MB](https://huggingface.co/gyung/lfm2-1.2b-koen-mt-v8-rl-10k-merged-GGUF) | LFM open licence | chrF++ 34.61 vs Gemma-3-4B 32.83, author-reported ([card mirror](https://featherless.ai/models/gyung/lfm2-1.2b-koen-mt-v8-rl-10k-merged)) |
| TranslateGemma 4B | [Q4 2,490 MB](https://huggingface.co/mradermacher/translategemma-4b-it-GGUF) | Gemma | en->ko MetricX 3.93 vs Gemma 3 4B 4.72, lower is better ([report](https://arxiv.org/pdf/2601.09012)) |
| Gemma 4 E2B | [Q4 3,107 MB](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF) | Apache-2.0 | WMT26 58.1 non-thinking ([Hy-MT3 report](https://arxiv.org/pdf/2611.27673)) |
| MADLAD-400 3B | [Q4 1,655 MB](https://huggingface.co/google/madlad400-3b-mt) | Apache-2.0 | no Korean figure found |
| NLLB-200 600M | — | [CC-BY-NC](https://huggingface.co/facebook/nllb-200-distilled-600M) | NLLB-3.3B was clearly last in human en->ko chat scores: 79.1 vs 93.4 ([WMT24 chat](https://arxiv.org/pdf/2410.11624)) |

- WMT26 figures above from the Hy-MT3 report are TransRubric scores averaged over the languages tested, by the model's own vendor; one of its two judges is DeepSeek-V4.1-Flash — [Hy-MT3 report](https://arxiv.org/pdf/2611.27673)
- Hy-MT3-7B beat non-thinking DeepSeek-V4.1-Flash on the report's average (86.12 vs 84.27), but not on WMT26 (81.7 vs 83.7) — [Hy-MT3 report](https://arxiv.org/pdf/2611.27673)
- Hy-MT2 documents prompt formats for terminology, style and user preferences — [Hy-MT2 card](https://huggingface.co/tencent/Hy-MT2-1.8B)
- **Hy-MT3-1.8B-StreamRevise**: tuned for live subtitles; input is current text + previous translation + recent source lines + state (in progress / finished). 1.13 GB file, ~1.24 GiB GPU memory in use, ~85 ms per partial and ~97 ms per final update on an RTX 3080. Trained only on Chinese/English/Japanese; Korean was tested only into Chinese (chrF++ 20.06). Author-reported — [model card](https://huggingface.co/febilly/Hy-MT3-1.8B-StreamRevise-GGUF)
- Translation-specialised small models show stronger over-politeness in Korean than general LLMs — [IAAI 2026](https://aclanthology.org/2026.iaai-1.3.pdf)

### Inferences
- GPU memory: 6 GB minus ~4.8 GB leaves ~1.2 GB. The 1.13 GB model needs ~1.24 GiB in use, so it does not safely fit; the 462-601 MB versions may. CPU is the safer place.
- Roles, in order of confidence: (1) fallback when both API providers fail; (2) instant grey preview replaced by the API result; (3) main translator — not advised on current evidence.
- The previous-draft + state prompt design can be copied to DeepSeek at no training cost (shortlist #2).

### Gaps
- No Korean-only scores for Hy-MT2/3, Kanana, EXAONE 1.2B or HyperCLOVA X SEED in translation were found. No CPU speed for Hy-MT3 on a laptop. The quality loss of the 1.25-bit build was not found in the text read.

## Quality estimation on the fly, post-editing, choosing between two translators

### Takeaway
LLM judges now beat COMET-type metrics, so use one offline. At runtime, quality checks cost time and memory, and post-editing has a mixed record. If two providers already race, choosing between their answers is the cheapest place to add a check.

### Cited Findings
- WMT26: prompted LLM judges outperformed all traditional and supervised metrics on error spans, scores and the new "is this error-free?" task; open models such as Gemma 4 were competitive; judges without a reference did very well — [WMT26 evaluation findings](https://aclanthology.org/2026.wmt-main.49.pdf)
- This reverses WMT25, where reference-based metrics beat LLMs at segment level — [WMT25 evaluation findings](https://aclanthology.org/2025.wmt-1.24.pdf)
- Quality-informed correction in WMT25: only 2 of 6 submissions beat the stronger baseline; minimal editing stayed hard. The subtask was dropped in 2026 — [WMT25](https://aclanthology.org/2025.wmt-1.24.pdf), [WMT26](https://aclanthology.org/2026.wmt-main.49.pdf)
- Sending only the lowest-scoring 30-50% of lines to a large model matched using it for all; sentence length and the small model's own token probability were about as poor as random — [Translate Smart, EMNLP 2025](https://arxiv.org/pdf/2502.12701)
- Contested: other work gets useful signal from model probability after adjustment (+0.208 Pearson on average over plain sequence probability) — [arXiv 2502.11115](https://arxiv.org/abs/2502.11115)
- On ASR transcripts, COMETKiwi-22 with tie calibration reached Kendall 39.4% (plain 34.6%, SpeechQE 29.2%), i.e. weak per line — [IWSLT 2026](https://aclanthology.org/2026.iwslt-1.36.pdf)
- Learned QE metrics favour shorter translations of the same source — [arXiv 2510.22028](https://arxiv.org/pdf/2510.22028); they also miss partial omissions and hallucinations — [M2PO, ACL 2026](https://aclanthology.org/2026.acl-long.469.pdf)
- COMETKiwi-22 is a 2.26 GB checkpoint under CC-BY-NC-SA — [model card](https://huggingface.co/Unbabel/wmt22-cometkiwi-da)

### Inferences
- QE sees the ASR text as truth: a fluent translation of a misheard line scores high. It cannot replace recognizer confidence.
- Cheap runtime checks without a model: output/input length ratio, wrong script, copied source, digits that disagree, repeated phrases, negation lost. On failure, take the second provider's answer. Good fit for irreversible output.
- After-the-fact post-editing conflicts with irreversible output; it can still improve a saved transcript.
- Offline judge: use a model family other than DeepSeek, since the WMT25 uncertainty paper links self-scoring to self-preference ([UvA-MT](https://aclanthology.org/2025.wmt-1.72.pdf)). Ask "error-free yes/no + error span", with the *reference* transcript as source.

### Gaps
- No runtime QE study on lines under ~8 words, or for Korean speech, was found.

## Cheap finetuning or preference training

### Takeaway
A public recipe shows ~18.5k examples and a small LoRA can teach streaming behaviour to a 1.8B model. Metric-rewarded training is risky. This remains a last resort.

### Cited Findings
- StreamRevise recipe: 18,555 examples (13,162 streaming steps, 2,610 repair steps, 2,783 whole sentences), attention-only LoRA rank 32, 2 epochs, 1,160 steps; ~16.6% of streaming steps train recovery from wrong drafts or ASR revisions. Dataset not released — [LoRA card](https://huggingface.co/febilly/Hy-MT3-1.8B-StreamRevise-LoRA)
- Korean-English LFM2 1.2B: 100k pairs of supervised training + 10k samples of reinforcement learning; chrF++ 32.96 vs 32.83 for Gemma-3-4B — [Liquid AI docs](https://docs.liquid.ai/examples/laptop-examples/lfm2-english-to-korean)
- M2PO preference training used ~20,000 source sentences with 8 candidates each on a 9B model — [ACL 2026](https://aclanthology.org/2026.acl-long.469.pdf)
- Rewarding with xCOMET/MetricX can cause reward hacking, down to repeating the source — [arXiv 2603.13045](https://arxiv.org/pdf/2603.13045)
- Data: AI Hub Korean-English set lists 400,000 spoken-style and 100,000 conversation pairs — [Korpora docs](https://ko-nlp.github.io/Korpora/en-docs/corpuslist/aihub_translation.html). kosp2e offers Korean speech with English translations — [arXiv 2107.02875](https://arxiv.org/pdf/2107.02875)

### Inferences
- Cheapest useful design: take AI Hub conversation pairs, corrupt the source with *our* recognizer's typical errors, build growing-prefix steps from them, and train a Korean-English version of StreamRevise. Tens of thousands of examples, not millions.
- Training will not fit beside the recognizer on 6 GB; it needs a separate GPU session.
- The +0.13 chrF++ LFM2 advantage over Gemma-3-4B is too small to mean much, and chrF++ is a weak quality measure.

### Gaps
- AI Hub licence and access terms not verified. No published result for ASR-noise finetuning on Korean-English conversation found.
