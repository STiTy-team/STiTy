# How production live speech translation products are built and behave (as of 25 December 2026)

Labels: **[V]** vendor claim or vendor documentation. **[M]** measurement by someone other than the vendor of the measured product. **[R]** reviewer's impression, no instrument. **[P]** patent text (shows intent, not that it ships). **[S]** seen only in a search-result excerpt; the page itself was not opened or refused access. Inferences are kept in the "Inferences" parts.

Delay numbers below are NOT comparable with each other. They mix time to first sound, average lag per word, wait after the end of an utterance, and text versus voice.

## 1. What do vendors disclose about pipeline, chunking, delay targets and correction?

### Takeaway
Two families ship. (a) Direct speech-to-speech models (Google Meet, Gemini Live Translate, OpenAI, ByteDance) emit append-only output with a built-in wait of about 2-3 s. (b) Chains of recognizer, translator and voice (Azure, DeepL, Palabra, Soniox text output) expose provisional and final text separately and let developers tune the commit rule. The chain family documents its commit rules; the direct family mostly does not.

### Cited Findings

**Google (Meet, Translate, Pixel, Gemini Live Translate)**
- [V] The 2025 research model is a streaming encoder over the previous 10 s of audio plus an autoregressive decoder. The wait is set in training by shifting target tokens to the right; the standard setting is 2 s, and computing time comes on top. Longer lookahead improves quality. — [Google Research](https://www.research.google/blog/real-time-speech-to-speech-translation/)
- [V] It says earlier chains had 4-5 s delay, accumulated errors, and forced turn-by-turn talk. — [Google Research](https://www.research.google/blog/real-time-speech-to-speech-translation/)
- [V] Training data was built by force-aligning source and synthesized target speech, and dropping examples that miss the delay requirement. — [Google Research](https://www.research.google/blog/real-time-speech-to-speech-translation/)
- [V] A fixed lookahead does not suit languages whose word order is far from English; a dynamic lookahead was named as future work. The published pairs were English with Spanish, German, French, Italian, Portuguese. — [Google Research](https://www.research.google/blog/real-time-speech-to-speech-translation/)
- [V] Pixel runs the direct model on the device, and Pixel Voice Translate also uses a chain to cover more languages. — [Google Research](https://www.research.google/blog/real-time-speech-to-speech-translation/)
- [V] Meet's product team called 2-3 s "sort of a sweet spot": faster was hard to follow, slower did not suit conversation. Their older chain had 10-20 s. — [Google blog](https://blog.google/products-and-platforms/products/workspace/google-meet-langauge-translation-ai/)
- [V] From 2 December 2026 Meet uses Gemini 4 Live Translate; typical wait before translated speech begins falls from "over three seconds to under two seconds". — [Workspace Updates, 3 Dec 2026](https://workspaceupdates.googleblog.com/2026/12/faster-more-accurate-real-time-speech-translation-in-Google-Meet-with-Gemini-4-Live-Translate.html?m=1)
- [V] Gemini 4 Live Translate API: 100 ms input chunks, continuous output "without waiting for turns", 60-minute sessions, closes after 120 s without client messages. Korean is supported. — [Gemini API docs](https://aistudio.google.com/docs/live-api/live-translate.md.txt)
- [V] Google Translate's older text mode (2021) re-translated the growing transcript on every update. Two fixes: hide the last few unstable words until the sentence ends (masking), and push the model toward what is already on screen (biasing). On English-German talks, rewritten words per final word fell from 2.1 to 0.1, with lag unchanged at 4.1 s and BLEU 20.4 to 20.2. — [Google Research](https://research.google/blog/stabilizing-live-speech-translation-in-google-translate/)

**OpenAI**
- [V] gpt-realtime-translate is a dedicated streaming model: audio in, audio plus transcript deltas out while the speaker talks. $0.034 per minute; over 70 input and 13 output languages. — [Model page, S](https://developers.openai.com/api/docs/models/gpt-realtime-translate); [Cookbook](https://developers.openai.com/cookbook/examples/voice_solutions/realtime_translation_guide)
- [V] Text deltas are simply appended; the guide documents no revision event. The client must keep sending silence between phrases. — [Realtime translation guide](https://developers.openai.com/api/docs/guides/realtime-translation.md)
- [V] No delay figure is published; the guide tells developers to measure first-audio and end-of-utterance delay separately. — [Realtime translation guide](https://developers.openai.com/api/docs/guides/realtime-translation.md)

**Microsoft (Azure, Teams)**
- [V] Azure translates interim recognition results into interim translations, and voices the final results. Its billing example applies a weighting coefficient of 3 for this intermediate traffic. — [Microsoft Learn](https://learn.microsoft.com/en-us/azure/ai-services/speech-service/speech-translation)
- [V] Live Interpreter identifies the language continuously, covers 76 input languages, and claims delay "on par with human interpreters" with no number. — [Microsoft Tech Community](https://techcommunity.microsoft.com/blog/azure-ai-foundry-blog/announcing-live-interpreter-api---now-in-public-preview/4453649)
- [V] "Post-stream refinement" (recognition only): a second pass runs in parallel on the same audio and replaces only the final segment. Partial-result delay is unchanged; the final may arrive slightly later. Microsoft claims a "double-digit relative" drop in final word error, largest on long utterances and proper nouns, without exact numbers. — [Microsoft Tech Community](https://techcommunity.microsoft.com/blog/azure-ai-foundry-blog/post-stream-refinement-is-now-generally-available-in-microsoft-foundry/4540174)
- [V] Teams offers two modes: simultaneous (up to 1,000 people) and consecutive, which translates after each speaker finishes (two languages, up to 50 people, ideally 10-15). — [Microsoft Support](https://support.microsoft.com/office/interpreter-in-microsoft-teams-meetings-and-calls-c7efe2bb-535d-42ab-a5c4-d2d91619b46d)

**DeepL Voice**
- [V] It predicts how a sentence may end and prefers wording that can absorb later words without a rewrite. Example: "Ich fand es" rather than "Ich habe es gefunden" for "I found it". It treats screen flicker as a cost to minimize and says about 1 s makes a huge difference. — [DeepL blog, Korean edition](https://www.deepl.com/ko/blog/translating-live-speech-with-deepl-voice)
- [V] API messages carry `concluded` segments ("will not change anymore", sent once) and `tentative` segments ("subject to change"), for both source and target text. — [DeepL API](https://developers.deepl.com/api-reference/voice/websocket-streaming.md)

**Soniox**
- [V] Translation starts mid-sentence, "chunk by chunk, without waiting for the full sentence". Source and translation chunks do not map one to one; translated tokens have no timestamps. — [Soniox docs](https://docs.soniox.com/stt/rt/real-time-translation)
- [V] End-of-utterance detection uses pauses, intonation and context, not silence alone. Hard cap on waiting: default 2000 ms, range 500-3000 ms. Suggested faster setting: level 2, sensitivity 0.3, cap 1500 ms. Finalizing earlier slightly reduces recognition accuracy. — [Soniox docs](https://docs.soniox.com/stt/rt/endpoint-detection)

**Palabra (the most open about its settings)**
- [V] Silence to confirm a segment: default 0.7 s, range 0.3-2.0, recommended 0.5-0.9. Long sentences can be split by a sentence splitter. Translating unconfirmed text is an option and is off in the recommended settings. — [Settings breakdown](https://platform.palabra.ai/docs/speech-to-speech/translation-settings-breakdown); [Recommended settings](https://platform.palabra.ai/docs/speech-to-speech/recommended-settings)
- [V] Voice output runs through a queue: target 5000 ms, maximum 20000 ms; above the maximum, older audio is dropped. Speech is sped up between 1.15x and 1.45x according to queue length. — [Settings breakdown](https://platform.palabra.ai/docs/speech-to-speech/translation-settings-breakdown)
- An older copy of Palabra's docs describes the silence setting differently (as a speaker count), so the platform page is used here. — [S, older docs](https://docs.palabra.ai/docs/streaming_api/translation_settings_breakdown)

**ByteDance (Doubao / Seed LiveInterpret 2.0)**
- [V] Direct model tuned with reinforcement learning. Per-step rewards: do not speak before a meaning unit is complete, speak once it is, quality, matched duration. Whole-sequence rewards: a lag penalty and overall quality. — [Technical report](https://arxiv.org/html/2507.17527v3)
- [V] Rewarding time alone shortened audio by about 35% and hurt quality; adding a quality reward fixed it. Rewarding only the whole sequence lowered delay but also quality. — [Technical report](https://arxiv.org/html/2507.17527v3)

**Apple, Samsung, Meta, Flitto, SK Telecom, Zoom, KUDO, iFlytek**
- [V] Apple: processing on the iPhone after language download. Phone calls get a spoken translation plus transcript; FaceTime gets translated captions. — [AirPods support](https://support.apple.com/en-lamr/123185); [iPhone support](https://support.apple.com/en-us/123720)
- [V, S] Samsung Interpreter has a Conversation mode (face to face) and a Listening mode (one-way speech). — [Samsung support](https://www.samsung.com/us/support/answer/ANS10000935)
- [V, S] Meta cut glasses delay from over 5 s to 2.7 s and uses a five-microphone array to separate wearer from partner. The page did not load in full. — [Meta](https://www.meta.com/blog/live-translation-ai-glasses-deep-dive/)
- [V, S] Flitto combines its own recognizer, neural translation and a large language model, and builds event-specific models for names and terms. — [Byline Network](https://byline.network/2025/02/05-130)
- [R] Flitto's text appears quickly and is refined a few seconds later as context arrives. — [ZDNet Korea, Oct 2026](https://zdnet.co.kr/view/?no=20261006143749)
- [R] SK Telecom's interpreted call is consecutive: speak, chime, then the translation. — [Newsis, Dec 2023](https://www.newsis.com/view/NISX20231214_0002558823)
- [V, S] Zoom describes recognition, translation and speech synthesis in "near real time" with no number. Korean is not among its announced voice languages. — [Zoom](https://www.zoom.com/en/blog/voice-translation-zoom/)
- [V, S] KUDO states 4.1 s average delay, without a method. — [KUDO](https://kudoway.com/solutions/live-speech-translation-for-venues-and-rooms)
- [V, S] iFlytek is reported to have cut delay to 2 s; the excerpt does not say which delay. — [CGTN, Oct 2025](https://news.cgtn.com/news/2025-10-15/China-s-iFLYTEK-shrinks-real-time-AI-translation-lag-to-2-seconds-1Htf5hVTdyo/p.html)

### Inferences
- "Fast provisional, slower final" is the common pattern in chain products (Azure, DeepL, Flitto). In our system the wait for confirmation is hidden from the reader. Showing the unconfirmed line as clearly provisional would cut the delay people perceive without touching the irreversible commit.
- Soniox's semantic endpoint and Palabra's 0.7 s silence are both commit rules that do not depend on repeated agreement between decodes. They are alternatives to compare with our ~1.4 s confirmation wait, not evidence that they would beat it.
- DeepL's "wording that can absorb later words" is a translation-side lever: an instruction to the translator, no new model needed. Untested for Korean.
- Palabra's queue rule (speed up, then drop the oldest audio) is the clearest published recipe for when voice output is added.

### Gaps
- Google does not publish how Gemini 4 Live Translate decides when to wait. Apple publishes no architecture or delay.
- I could not find official documentation of Azure's partial-stability properties in this session.
- No technical disclosure found for Papago/Clova real-time interpretation, Kakao, Wordly or Interprefy's AI product. Two third-party sites give Papago numbers without sources; they are not used here.

## 2. Final versus provisional text, two people on one device, short replies, barge-in, own-speech echo, language detection

### Takeaway
Text products mark provisional and final text; voice products only append. For two people on one device, vendors either keep a tap-to-speak button, offer automatic switching as an option, or tell people to take turns. Echo of the device's own voice is almost undocumented by large vendors; the best public account is a Korean-English telephone research system.

### Cited Findings

**Text stability**
- [M] Google's caption study (123 people): flicker correlated with distraction (0.33) and fatigue (0.36). Rules that helped: append at the end freely; change words in the middle only if line breaks stay put; rewrite only when the meaning changes (sentence similarity below 0.85). Users preferred stability over accuracy for text already shown. (Google studied its own method.) — [Google Research](https://research.google/blog/modeling-and-improving-text-stability-in-live-captions/)
- [M, S] A pilot with 14 users (German to Czech subtitles) found flicker had little effect on comprehension, and advanced source-language speakers preferred lower delay over fewer rewrites. — [WMT 2022](https://arxiv.org/pdf/2203.02458)

**Two people, one device**
- [V] Google Translate Conversation mode: speakers "take turns speaking"; the microphone detects when one language stops and the other starts. Face-to-face view gives each person half the screen in their own language. There are also Listening and Text-only modes. — [Google Translate Help](https://support.google.com/translate/answer/6142474?)
- [V, S] DeepL Voice for Conversations: each speaker taps their own microphone by default. Automatic speaker detection is a switch that replaces two buttons with one. Split screen mirrors one half. — [DeepL Help](https://support.deepl.com/hc/en-us/articles/17090280797596-Translate-1-1-conversations)
- [P] Google patent US 11710496: early button presses label who is speaking, the device learns a voice model for each person, and the buttons disappear once the model is accurate enough. It works on ~250 ms audio pieces with at most ~250 ms to notice a speaker change, and updates itself only above a confidence threshold (example 85%). It names two button problems: starts cut off, and turns held open by noise while waiting for a 2.5 s silence. — [Google Patents](https://patents.google.com/patent/US11710496B2/en)
- [V] Meet tells users to wait until the translation symbol on the speaker's tile disappears before replying. — [Meet Help](https://support.google.com/meet/answer/16221730?hl=en)
- [V] Teams Interpreter is not optimized for rapid exchanges, interruptions or overlap; it advises short sentences and one language per speaker. — [Microsoft Support](https://support.microsoft.com/office/interpreter-in-microsoft-teams-meetings-and-calls-c7efe2bb-535d-42ab-a5c4-d2d91619b46d)
- [V, S] A 2023 KUDO release recommends its AI only for one-to-many use, not back-and-forth talk. — [KUDO](https://kudoway.com/product-release/multi-way-speech-translation-among-latest-kudo-ai-features-to-go-live/)

**Pauses and short replies**
- [R] Timekettle W4 Pro: a pause in mid-sentence makes the system insert a wrong sentence end and start a new sentence. — [Notebookcheck](https://www.notebookcheck.net/Business-earbuds-interpreter-Timekettle-W4-Pro-with-AI-tested-Star-Trek%27s-tricorder-or-the-babel-fish-at-last.926005.0.html)
- [R] Apple: natural pauses or breaths were treated as new sentences, fragmenting the text. — [Which?](https://www.which.co.uk/news/article/we-tested-apples-live-translation-feature-does-it-really-work-aClEt6o0zOut)

**Barge-in and own-speech echo**
- [M, authors' own system] WIGVO, a Korean-English phone relay built on OpenAI Realtime: with one session, the played translation came back after ~80-600 ms and was translated again. A correlation-based echo detector cut loops from 8/10 to 3/10 but misfired, so it was removed. — [WIGVO repository](https://github.com/wigtn/wigvo)
- [M, authors' own system] The replacement: feed silence to the recognizer while the device speaks, plus a 0.3 s margin; during that window only loud input (≥400 RMS, versus 150 normally) passes as a real interruption. They report 0 echo loops and 358 interruptions that got through. Filtered audio must be replaced by silence frames, not dropped, or voice detection breaks. — [WIGVO repository](https://github.com/wigtn/wigvo)
- [V] OpenAI's examples lower the original voice to 0.15 volume while the translation plays, and recommend lowering over muting. — [Cookbook](https://developers.openai.com/cookbook/examples/voice_solutions/realtime_translation_guide)
- [M] CHI 2015 study (23 pairs): 41.3% of participants said their speech collided with the synthesized translation, partly because "um" was taken as a sentence end. The authors advise showing system state, not speaking while the user speaks, and an easy switch for the voice. — [Hara & Iqbal](https://microsoft.com/en-us/research/wp-content/uploads/2016/02/pn1497-haraA.pdf)

**Language detection**
- [V] Gemini 4 Live Translate stays silent by default when the input is already in the target language. Detection can struggle with heavy accents, similar languages (Spanish/Portuguese) and rapid switches. — [Gemini API docs](https://aistudio.google.com/docs/live-api/live-translate.md.txt)
- [V] OpenAI's model also tries not to translate speech already in the target language, so mixed-language speech can sound choppy. — [Cookbook](https://developers.openai.com/cookbook/examples/voice_solutions/realtime_translation_guide)
- [V] Meet lets each user list languages they understand, which are then not translated. — [Workspace Updates, Oct 2026](https://workspaceupdates.googleblog.com/2026/10/real-time-speech-translation-in-google-Meet-expands-to-63-languages-with-automatic-language-detection.html)
- [V] Palabra can restrict detection to a listed set of languages. — [Settings breakdown](https://platform.palabra.ai/docs/speech-to-speech/translation-settings-breakdown)
- [R] In one Korean test of Google Translate, headphone mode labelled Hindi as English and repeated sentences; text mode switched quickly. — [IT Donga via Daum, June 2026](https://v.daum.net/v/202LDzztmt)

### Inferences
- Restricting detection to a short list the user picks is cheap and directly targets confusion between Latin-script languages, at the cost of languages that appear unannounced. A soft preference for listed languages would keep both.
- For one microphone, half-duplex is the pragmatic start: silence to the recognizer while the device speaks, with a loudness exception for interruptions. The RMS values are for telephone audio and would need re-measuring.
- Wrong sentence ends at thinking pauses are the most repeated complaint in reviews. A sentence-aware commit rule should therefore be judged on hesitations as well as speed.

### Gaps
- No vendor documents how it treats very short replies ("네", "yes"). Nothing found, in English or Korean.
- No large vendor documents suppression of its own synthesized speech on an open speaker.

## 3. What delay is stated or measured, and what do users accept?

### Takeaway
Current direct systems start at roughly 2-3 s, and measured average lag in text is about 2-5 s. Human interpreters run at about 2-5 s. I found no study giving a hard acceptance limit in seconds for translated conversation; the evidence says quality, completeness and pauses matter alongside delay.

### Cited Findings

**Measured by others**

| System | Result | Conditions | Source |
|---|---|---|---|
| Gemini 3.5 Live Translate | average lag 1.98-3.05 s | English-Chinese both ways, text output, network included | [Babelfish paper](https://arxiv.org/html/2611.37088) |
| gpt-realtime-translate | average lag 2.87-4.86 s | same; through proxies from China, some values estimated | [Babelfish paper](https://arxiv.org/html/2611.37088) |
| Four unnamed commercial systems, text | average lag 2.41-8.40 s, long speech | Chinese-English; measured by competitor ByteDance | [Seed report](https://arxiv.org/html/2507.17527v3) |
| One unnamed commercial system, voice | average lag 33.92-48.21 s, long speech | same; the voice falls further and further behind | [Seed report](https://arxiv.org/html/2507.17527v3) |
| Seed LiveInterpret 2.0 (own system) | text 2.58-2.71 s, voice 4.75-5.18 s, long speech | the paper's headline "about 3 s" is lower than these voice averages | [Seed report](https://arxiv.org/html/2507.17527v3) |
| WIGVO, Korean-English calls (own system) | 555 ms median one way; 2684 ms median, 9963 ms 95th percentile the other way | recognition is ~97% of the slower direction | [WIGVO](https://github.com/wigtn/wigvo) |

**Reviewers' impressions, not instrumented**
- Apple AirPods, Japanese to English: about 2-5 s. — [BGR](https://www.bgr.com/2310629/apple-airpods-live-translation-test-japan/)
- SK Telecom call: about 2 s after speaking. — [Newsis](https://www.newsis.com/view/NISX20231214_0002558823)
- Timekettle W4 Pro: claimed 0.2 s; the reviewer saw 7-10 s on a sports clip and voice 2-3 sentences behind. — [Notebookcheck](https://www.notebookcheck.net/Business-earbuds-interpreter-Timekettle-W4-Pro-with-AI-tested-Star-Trek%27s-tricorder-or-the-babel-fish-at-last.926005.0.html)
- Google Translate, English to Korean: text nearly simultaneous; voice "a few seconds" behind, with lag, stutter and repeats growing after about two minutes. — [IT Donga via Daum](https://v.daum.net/v/202LDzztmt)

**Human interpreters and users**
- [M, S] A review cited in a 2022 paper puts average ear-voice span (interpreter's lag) at 2-3 s with a peak of 10 s. Other studies: 4.1 s for 16 professionals, and 3 s for English to Korean. — [Fantinuoli & Montecchio and related results](https://ar5iv.labs.arxiv.org/html/2201.02792)
- [M] Interpreters using an assistance tool tolerate 3 s of tool delay without major loss. This is about interpreters, not listeners. — [arXiv 2201.02792](https://arxiv.org/abs/2201.02792)
- [M] In 622 Chinese-English segments, professional interpreters started after a median of 4.0 s (mean 4.59 s). Start delay alone correlated only .318 with how prompt experts judged them; adding features of the output text raised it to .632. — [Zhang & Nakamura, Nov 2026](https://arxiv.org/pdf/2611.28566)
- [M] CHI 2015: 43.5% of participants said delay disrupted communication, and some preferred text because waiting for the voice was slow. — [Hara & Iqbal](https://microsoft.com/en-us/research/wp-content/uploads/2016/02/pn1497-haraA.pdf)
- [V] Interprefy quotes about 5 s for human interpreters. — [Interprefy](https://knowledge.interprefy.com/what-is-the-sound-delay-between-the-speaker-and-the-interpretation)
- [S] ITU-T G.114 advises keeping one-way delay under 400 ms for network planning, with most applications unaffected below 150 ms. It covers ordinary calls, not translation. — [ITU-T G.114](https://www.itu.int/rec/T-REC-G.114/index.html)

### Inferences
- Our 3.8-3.9 s sits inside the human range and near the slower commercial results, but above the 2-3 s that Google aims for. The definitions differ, so this is orientation, not a ranking.
- Reporting several numbers (first provisional text, final text, worst 5%) would describe the experience better than one average. The tail in WIGVO is almost four times its median.
- Voice delay grows over time because translated speech can take longer than the original. Any voice stage needs a catch-up rule from day one.

### Gaps
- No ITU recommendation on acceptable delay for speech translation was found.
- No instrumented delay test of AirPods, Meet, Teams, Samsung or Papago was found.

## 4. Failure handling, fallbacks, confidence display, glossaries

### Takeaway
Glossaries are common and applied at three points: recognition, checking, translation. Confidence is almost never shown to users. Published fallbacks are plain: show the text, reconnect, or switch to a simpler chain.

### Cited Findings

**Glossary**
- [V] Palabra separates three lists: words to recognize, terms to verify, and translation pairs. — [Settings breakdown](https://platform.palabra.ai/docs/speech-to-speech/translation-settings-breakdown)
- [V] DeepL matches glossary terms against the streaming transcript, so a multi-word term is matched only when its words are transcribed together. — [DeepL API](https://developers.deepl.com/api-reference/voice.md)
- [V] Soniox takes background text, names, custom vocabulary and fixed translation pairs. — [Soniox docs](https://docs.soniox.com/stt/rt/real-time-translation)
- [V] OpenAI's translation model accepts no glossary or prompt and may substitute wrong names. — [Cookbook](https://developers.openai.com/cookbook/examples/voice_solutions/realtime_translation_guide)
- [V] Gemini 4 Live Translate accepts glossary and formality instructions, only at session start. — [Gemini API docs](https://aistudio.google.com/docs/live-api/live-translate.md.txt)

**Failure and fallback**
- [M, authors' own system] WIGVO keeps a 30 s audio buffer, re-transcribes it after a dropped session, and after 10 s of failure switches to a simpler chain. It caps speech at 8 s against noise, and blocks known invented phrases with a 15-pattern list (109 blocked). — [WIGVO](https://github.com/wigtn/wigvo)
- [V] Meet suggests rephrasing, or using captions or chat when translation is poor. — [Meet Help](https://support.google.com/meet/answer/16221730?hl=en)
- [V] Apple suggests moving the iPhone closer to the speaker in noise. — [Apple Support](https://support.apple.com/en-lamr/123185)
- [P] EzDubs patent US 12706082: when the gap to the next translated piece is too long, insert filler ("um", breathing) or stretch nearby speech. — [Google Patents](https://patents.google.com/patent/US12706082B2/en)

**Confidence**
- [M] CHI 2015 recommends telling users when and why recognition was weak, keeping a visible history, and allowing typed input for names. — [Hara & Iqbal](https://microsoft.com/en-us/research/wp-content/uploads/2016/02/pn1497-haraA.pdf)
- A 2026 position paper proposes that the system ask for repetition or signal mishearing. Its cutoffs (recognition 0.75, translation 0.6) are illustrative, not validated. — [Fantinuoli](https://arxiv.org/html/2606.16009)
- [R] A reporter used the source text shown beside Flitto's translation to check doubtful lines. — [MTN, Dec 2026](https://news.mtn.co.kr/article/2026120315262889420)

### Inferences
- Our "unclear" mark goes beyond what I saw documented in shipped products. Pairing it with a prompt to repeat would follow the CHI 2015 advice.
- The brief rules out a glossary in the translation prompt. Palabra's "verification" list (correcting recognized text before translation) is a different point of use, but its mechanism is not described.

### Gaps
- No product page describing a user-facing confidence display was found. That is absence of evidence, not proof.

## 5. Independent reviews of Korean-English quality

### Takeaway
Two sources give numbers, both with serious caveats. In the caption study, rewriting was heavy for Korean in Teams and Zoom and much lower in DeepL. In a Korean-source benchmark, recognizer-plus-LLM chains beat most all-in-one live models.

### Cited Findings

**Slator caption study** (28 linguists, blind; podcasts, ~12 minutes per language)
- [M] Error score, lower is better, and churn (share of video frames where the caption changed). — [Slator report hosted by DeepL](https://www.deepl.com/files/Slator_-_Language_Quality_Assessment_of_AI_Translated_Captions__1_.pdf)

| Product | EN>KO errors | KO>EN errors | EN>KO churn | KO>EN churn |
|---|---|---|---|---|
| Google Meet | 237 | 329 | 19.76% | 12.11% |
| Microsoft Teams | 277 | 173 | 38.45% | 26.74% |
| Zoom | 204 | 199 | 25.28% | 26.35% |
| DeepL Voice for Teams | 88 | 53 | 11.96% | 10.12% |
| DeepL Voice for Zoom | 117 | 66 | 6.83% | 7.29% |

- Caveats: DeepL ran with a glossary and an informal-style setting (plus spoken terms in Teams), the others on default settings. The report is hosted by DeepL. Slator says it kept full editorial control. Churn also counts normal text growth. Delay was not reported. — [Same report](https://www.deepl.com/files/Slator_-_Language_Quality_Assessment_of_AI_Translated_Captions__1_.pdf)

**Community benchmark, Korean speech into English, Japanese and Chinese pooled** (LLM judge, penalty, lower is better)
- [M] Gemini 3.5 Transcribe + GPT-6 Luna 0.638; Soniox recognition + GPT-6 Luna 0.802; Qwen3-ASR 1.7B + Gemma 4 26B 1.303. All-in-one: Qwen 3.8 Live Translate 1.883, Gemini 4 Live 2.145, Gemini 3.5 Live 3.560, Soniox Translate 4.683. — [Benchmark repository](https://github.com/kapitalismho/korean-llm-context-translation-benchmark)
- [M] Text input only: GPT-6 Luna 0.218, DeepSeek V4.1 Flash 0.471, Papago Web 2.844, DeepL API 3.974, Google Cloud Basic 4.503. — [Benchmark repository](https://github.com/kapitalismho/korean-llm-context-translation-benchmark)
- Caveats: one author, not peer reviewed, the run is flagged `benchmarkValid: false` over 7 missing translations, the judge is an OpenAI model (as is the top system), English is not reported separately, and delay is not measured. — [Benchmark repository](https://github.com/kapitalismho/korean-llm-context-translation-benchmark)

**Other Korean evidence**
- [M, authors' own system] WIGVO: COMET 0.71 English to Korean, 0.62 Korean to English, against machine-made references on phone audio. — [WIGVO](https://github.com/wigtn/wigvo)
- [R] Google Translate, English to Korean: meaning preserved, some awkward word choices. — [IT Donga via Daum](https://v.daum.net/v/202LDzztmt)
- [R] Flitto, English to Korean: some lines too literal or awkward (MTN); at a talk, comprehension roughly on par with a human interpreter, with a warning about names and new terms (ZDNet Korea). — [MTN](https://news.mtn.co.kr/article/2026120315262889420); [ZDNet Korea](https://zdnet.co.kr/view/?no=20261006143749)
- [R] AirPods Max 2 on a flight: fine for short announcements, recognition unstable with background sound. Language direction not stated in what I read. — [News1](https://www.news1.kr/amp/it-science/mobile/6154008)
- [R, S] Company representatives put Korean-English AI interpreting in the mid-90% range; this is industry self-assessment. — [Seoul Economic Daily via Daum](https://v.daum.net/v/20251015183230435)

### Inferences
- The benchmark supports keeping a recognizer-plus-LLM chain, and the translator family we use ranks high for Korean text. It says nothing about delay, which is where direct models have the advantage.
- Slator's Korean churn figures fit Korean's verb-final order, but DeepL's low churn shows it is not unavoidable.

### Gaps
- No independent Korean-English test of Samsung Interpreter, Papago voice, Apple, Kakao or Timekettle with numbers was found. ITWorld Korea's Apple review is a German-English test by a Macworld editor, not a Korean one ([ITWorld Korea](https://www.itworld.co.kr/article/4110184/ios-26%EC%9D%98-%EB%9D%BC%EC%9D%B4%EB%B8%8C-%EB%B2%88%EC%97%AD-%EA%B8%B0%EB%8A%A5-%EB%B2%A0%ED%83%80-%EC%A7%81%EC%A0%91-%EC%B2%B4%ED%97%98%EA%B8%B0.html)).

## 6. Design lessons a small team can copy

### Takeaway
Most useful and cheapest: show provisional text openly, separate the commit rule from the display rule, handle own-speech echo by half-duplex, and report delay as several numbers. All items below are my inferences from the findings above and are untested on our system.

### Cited Findings
- The evidence for each lesson is cited in sections 1-5; the closest source is linked beside each lesson below.

### Inferences
1. **Two-state text.** Send `concluded` and `tentative` separately, as [DeepL](https://developers.deepl.com/api-reference/voice/websocket-streaming.md) does. Commit stays irreversible; the reader sees words earlier.
2. **Calm rendering.** Append freely, avoid moving lines, rewrite visible text only when the meaning changes ([Google captions](https://research.google/blog/modeling-and-improving-text-stability-in-live-captions/)). Hide the last unstable words of a draft ([Google Translate](https://research.google/blog/stabilizing-live-speech-translation-in-google-translate/)).
3. **Meaning-based end of utterance with a hard time cap** ([Soniox](https://docs.soniox.com/stt/rt/endpoint-detection)). This differs from the ruled-out energy endpointing because it uses words and intonation. The vendor itself warns of slightly lower accuracy.
4. **Extendable wording.** Ask the translator for drafts that later words can extend without a rewrite ([DeepL](https://www.deepl.com/ko/blog/translating-live-speech-with-deepl-voice)). Costs only prompt tests.
5. **Refine the record, not the live line.** Azure replaces the final segment with a second pass ([Microsoft](https://techcommunity.microsoft.com/blog/azure-ai-foundry-blog/post-stream-refinement-is-now-generally-available-in-microsoft-foundry/4540174)). Re-decoding finished lines gave us no gain, so this is low priority.
6. **Voice output rules before voice output.** Queue target, speed-up range, drop rule ([Palabra](https://platform.palabra.ai/docs/speech-to-speech/translation-settings-breakdown)); silence to the recognizer while speaking, with an interruption exception ([WIGVO](https://github.com/wigtn/wigvo)).
7. **Visible system state.** Show listening, translating and speaking, so people know when to talk ([CHI 2015](https://microsoft.com/en-us/research/wp-content/uploads/2016/02/pn1497-haraA.pdf); [Meet](https://support.google.com/meet/answer/16221730?hl=en)).
8. **Bootstrapped speaker labels.** One tap each at the start, then automatic ([Google patent](https://patents.google.com/patent/US11710496B2/en)). Patented, so treat it as an idea to study rather than copy into a product.
9. **User-picked language list** as a soft preference ([Palabra](https://platform.palabra.ai/docs/speech-to-speech/translation-settings-breakdown), [Meet](https://workspaceupdates.googleblog.com/2026/10/real-time-speech-translation-in-google-Meet-expands-to-63-languages-with-automatic-language-detection.html)).
10. **Measure churn and tail delay.** Slator's screen-recording method (10 frames per second, text recognition, compare frames) works on any product, so we could measure competitors and ourselves the same way ([Slator](https://www.deepl.com/files/Slator_-_Language_Quality_Assessment_of_AI_Translated_Captions__1_.pdf)).

### Gaps
- Pages that refused access or loaded only partly: DeepL help (403), Slator's article on Google (403), Android Authority's Timekettle piece (403), Samsung's Korean service page (502), Meta's deep dive (title only).
- Patents were read only in part (first 100,000 characters each). No Apple, Samsung or Naver patent on this topic was found in one search.
