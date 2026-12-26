# Team settings (section 1.1), answered 2026-12-14

| Setting | Value |
|---|---|
| API budget | $0: local models only for now. If a model runs out of GPU memory, stop and ask; the team will give an API key |
| Final translator | local `tencent/Hy-MT2-1.8B` (no API translator yet) |
| Machine and GPU | `tp1` laptop, GPU 0 = RTX 1000 Ada 6 GB; Cohere and Hy-MT2 must fit there |
| Northstar data | `STITY_DATA_ROOT=~/Desktop/skkai/datasets` (clone of STiTy-team/datasets `63c039c`, r1). Scene audio copied from `~/archive/real-final/skkai/datasets/northstar-260928/audio` and installed with `make install NAME=northstar-260928`. New sets (northstar-v3, slices) are built in this directory |
| YouTube licence | standard licence OK for internal research |
| Who to ask | Hyoungjoo, in the Claude Code session |

Differences from the prompt: one 6 GB laptop GPU instead of a 4090, so stack L (Qwen3.5-4B on vLLM) and
Cohere Transcribe 2.0 next to a translator may not fit in fp16; stack F has no API. Repo configs are gitignored
(canonical copies in S3), so agent configs are force-added on the local `agent/main` branch.

Update 2026-12-17 (user approval): keep $0 local-only budget, and installing quantization packages (`bitsandbytes`, etc.)
is approved so Cohere Transcribe 2.0 (2B) + 4-bit Hy-MT2-1.8B or 4-bit instruction-following local MT (Qwen3-4B / Gemma-3-4B)
can fit together on the 6 GB GPU.

Update 2026-12-21 (user direction):
- Fixed ASR model: `CohereLabs/cohere-transcribe-2.0` standalone on the 6 GB GPU.
- Fixed MT model: `deepseek/deepseek-v4.1-flash` via OpenRouter (`OPENROUTER_API_TOKEN` in `.env`; Letsur key was invalid/401).
- Datasets path: `STITY_DATA_ROOT=/home/hyoungjoojin/Desktop/projects/skkai/datasets` (moved from `~/Desktop/archive/skkai/datasets` on 2026-12-22).
- Current phase: full-system optimization on Cohere 2.0 FP16 (`beam=2`) + DeepSeek v4.1 Flash (OpenRouter), spanning front-end/hallucination modules (`FE-03`, `HG-02`), ASR, commit controller + parallel execution (`cascade:revise`, `PX-01`), and translation (`TR-06`, `CX-01`, `TR-01`).

Update 2026-12-23 (user direction): OpenRouter spend capped at $5 from this date; finetuning allowed; other recognizers and
translators may be tried; judge the transcripts and translations as well as the scores. Audio is not sent to external services.

Update 2026-12-26 (user direction): Active mainline branch is now `codeep` (treat `codeep` like `main`; do not use `main` for now). Force-added agent configs and merged experiments live on `codeep`.
