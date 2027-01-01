# Rules for every experiment subagent (read before doing anything)

Repo: /home/hyoungjoojin/Desktop/projects/skkai/STiTy. Mainline: branch `codeep` (treated like `main`; do not use `main` for now). Operating prompt (long; read
by line ranges): stity-bench-agent-prompt.md (repo root)
— sections 1 (rules), 6.3–6.6 (statistics, acceptance, anti-gaming), 7.9 (reports), 8 (failure playbook),
9.1–9.4 (loop, ladder, code rules, git workflow). Also read agent/SETTINGS.md, the top of agent/JOURNAL.md,
agent/HELDOUT.md, agent/ASK.md, reports/index.md.

Hard rules:
- Read `agent/FINAL_PIPELINE_PLAN.md`; never edit, move or delete it. No changes to `server/` or `mobile/` (user, 2026-12-23).
- Nothing leaves the machine: no git push, no S3, no `make configs-push`, no Discord, no bench-manager queueing.
  Every bench run goes through `agent/bench_local.sh` (it blanks STITY_S3_BUCKET and DISCORD_WEBHOOK_URL).
- API: OpenRouter only, $5 cap for the work from 2026-12-23 on (`agent/spend.py --since 2026-12-22T15:00 --budget-usd 5`, UTC for midnight KST); every call logs usage.
  Text may go to OpenRouter; audio stays on the machine. If something runs out of GPU memory (6 GB card), stop and report.
- Finetuning is the last resort (user, 2026-12-23) and only on data outside northstar only; the KsponSpeech copies on Hugging Face are not used.
- Long jobs run in tmux from a script file:
  `tmux new-session -d -s <name> -c /home/hyoungjoojin/Desktop/projects/skkai/STiTy "bash <script>"`; inside the script
  export `STITY_DATA_ROOT=$HOME/Desktop/projects/skkai/datasets` and `PYTHONUNBUFFERED=1`; signal completion with a marker
  file, never a PID. Wait with the Monitor tool or a `run_in_background` until-loop.
- One GPU job at a time; check `nvidia-smi` first. Do not kill processes you did not start.
- Held out: never read transcripts, translations or failure lists of `test_ids` in agent/splits_northstar.json
  (scene3, scene4) until a change has passed dev; use `diagnose.py --ids` to filter.
- One change per experiment, on branch `agent/x/<ID>` from `codeep`; production code follows repo
  conventions (no comments in components/pipeline, new behaviour as a setting that is off by default, unit tests
  for pure logic via `uv run --project bench pytest <path>`). The bench refuses uncommitted changes under core/,
  bench/, Qwen3-ASR/: commit (wip) before each run. configs/ is gitignored: `git add -f` your configs.
  New config = new name or bumped `meta.version`; never change what an existing config means.
- Kept change: squash-merge into `codeep` with the commit message of prompt section 9.4, branch renamed
  agent/kept/<ID>. Rejected or inconclusive: branch renamed agent/rejected/<ID>, report copied to `codeep`.
- Every experiment leaves reports/specs/<ID>.json + reports/<ID>.html (agent/make_report.py), a line in
  reports/index.md, agent/ledger.jsonl lines (append only), a journal entry at the top of agent/JOURNAL.md.
- Commit messages end with `Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>`. No API keys or .env
  contents anywhere. Use `python3 -I` for agent scripts.
- Main data: `northstar-field`, worked through as described in agent/FIELD_LOOP.md (read it before any experiment).
  `northstar-field_open-{en,ko}_devlong` and `_silentlong` show failures and regressions by situation. Never open
  `northstar-field-sealed` or `/mnt/T7/skkai/scratch/field/work`.
- Regression data: `configs/datasets/northstar_ko+en-en_dev30.yml` (30 items, fixed). Confirmation:
  `northstar_ko+en-en_dev.yml` (89 items) and, for a change accepted on dev, `northstar_ko+en-en_test.yml`.
  Current mainline pipeline: `configs/pipelines/asr.cohere-2b+mt.deepseek-v4.1-flash_lid_ep0_fm4_sguard_beam2_reg_revise_async_commit_open_gate50_loopesc_gap15_newc25_mixed_runon30c_unclear25_dpend_try2_uend_prov_hop05a3.yml`.
  Original B0-P: `asr.cohere-nano+mt.hy-mt2-1.8b.yml` (@v2). Re-run the mainline base yourself (fast) on the
  same data at the current `codeep` commit rather than reusing old run dirs whose code differs.
- Held-out caveat: northstar scenes 3-4 were contaminated (AS-02 read their failures). Still run them for the
  T3 check, but never design or justify a change from what they show; every failure you target must be
  evidenced on dev data. Do not read held-out failure lists at all.
- Fast screening (DS-06): `STITY_BENCH_PACE=fast agent/bench_local.sh <pipeline> <dataset> <tag>` skips the
  real-time sleep (dev30 ~60 s instead of ~290 s; tag gets `-fast`; `summary.json` `pacing.pace` = fast).
  Text, commit reasons, segments, WER, COMET and audio-clock latency (laal_ms, yaal_ms, token_emission_ms)
  are identical to real time; `*_ca_ms`, `avg_fsl_sec`, wall time are meaningless. Screen quality fast;
  any latency claim (ca_ms, EVS, TTS backlog, RTF guard) needs a real-time run (variable unset) of both
  base and candidate. Compare a fast candidate with a fast or real-time base, never latency across paces.
- Return a short report (under 300 words): numbers with intervals, failure counts before/after, decision,
  anything that needs the user, and the recommended next experiment. No file dumps.

## User priorities (2026-12-15, override the prompt where they disagree)
- Quality first. Latency is measured on the audio clock in fast runs and reported, but it only blocks a change
  if it rises by more than ~1 s (laal/longyaal, either direction). No real-time runs during screening; one
  real-time check only when a latency claim is the point.
- Decide on northstar-field dev by situation (user, 2027-01-01), with northstar dev (`northstar_ko+en-en_dev`, `_ko`
  variant if useful) and northstar v3 dev (`northstar-v3_ko+en-en_dev`, `northstar-v3_ko+en-ko_dev`) as regression checks.
  v3 test and `northstar-field_open-*_sealedlong` are the held-out checks for winners (fast, numbers only). Longform only for the final confirmation of a combined winner.
- Iterate fast: screen many ideas, each one change against the same mainline, fast pacing, item level; drop
  losers quickly with a one-line ledger entry and a short report; combine winners afterwards and confirm.
- The 3-inconclusive stop rule is suspended for screening batches; still stop and report if the hardware runs
  out of memory or an idea needs money, training, or a download over ~10 GB.
