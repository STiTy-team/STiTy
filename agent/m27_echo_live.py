"""M27: play the server's own speech back into the microphone of a running server, between human lines.

fake recognizer, no GPU:   bench/.venv/bin/python agent/m27_echo_live.py --out DIR
real recognizer:           bench/.venv/bin/python agent/m27_echo_live.py --out DIR --config PIPELINE --lines 40

Each mode starts its own server: silent (speech is asked for but never reaches the microphone), off
(tts.drop_echo off) and on. Human lines come from northstar scenes 5-6; every fourth one starts before
the playback ends. The phone speaks every translation it gets, as the app does for one person.
"""
import argparse, asyncio, base64, difflib, json, os, signal, statistics as st, subprocess, sys, time, urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "server"), str(ROOT / "agent")]
MAIN = Path(subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=ROOT, capture_output=True, text=True).stdout.strip()).parent
TTS_PY = MAIN / "core/components/transcription/cohere/.venv/bin/python"
SR = 16000
STEP = SR // 10
LOOPS_SPOKEN = 2

FAKE = """meta:
  description: Scripted recognizer and translator for agent/m27_echo_live.py
  tags: [cascade, mock]
pipeline:
  name: cascade:revise
  min_src_words: 3
  src_step_words: 1
  force_prefix: true
  draft_pending: true
  sentence_slot: true
  early_speak: true
  transcription: m27_script
  translation: m27_script
commit: punct
gpu_memory_utilization: 0.1
"""


def human_lines():
    from m21_echo_probe import NS, dev_lines, read_wav

    rows = sorted((l for l in dev_lines() if l["split"] == "test"), key=lambda l: (l["group"], l["offset"]))
    scenes = {g: read_wav(NS / f"audio/{g}.wav") for g in {l["group"] for l in rows}}
    for l in rows:
        l["samples"] = scenes[l["group"]][int(l["offset"] * SR): int((l["offset"] + l["duration"]) * SR)]
    return rows


def first_sentence(text):
    words = text.split()
    ends = [i for i, word in enumerate(words) if i >= 2 and word[-1] in ".?!"]
    return " ".join(words[: ends[0] + 1]) if ends else text


def serve():
    from core.components.registry import Partial, Transcribed
    from core.components.transcription import transcribers
    from core.components.transcription.base import Transcriber
    from core.components.translation import translators
    from core.components.translation.base import Translator

    script = Path(os.environ["M27_SCRIPT"])

    @transcribers.register("m27_script")
    class ScriptedTranscriber(Transcriber):
        def start(self, **_):
            self.heard = self.seq = self.done = self.step = 0

        def _partial(self, line, ready=False):
            self.seq += 1
            text = line["text"]
            return Partial(text=text, language=line["language"], seq=self.seq, pending=first_sentence(text), decode_step=self.seq,
                           ready_end_eol=first_sentence(text) if ready else "", vad_silence_sec=0.35 if ready else 0.0)

        async def transcribe(self, audio):
            self.heard += len(audio) // 2
            now, out = self.heard / SR, []
            lines = [json.loads(raw) for raw in script.read_text().splitlines()]
            for line in sorted(lines, key=lambda l: l["end"])[self.done:]:
                due = [line["start"] + 0.5 * (line["end"] - line["start"]), line["end"] - 0.1, line["end"] + 0.4]
                while self.step < 3 and due[self.step] <= now:
                    self.step += 1
                    if self.step < 3:
                        out.append(self._partial(line, ready=self.step == 2))
                    else:
                        out.append(Transcribed(line["text"], line["language"], "vad", now, 0.0))
                if self.step < 3:
                    break
                self.step, self.done = 0, self.done + 1
            return out

        async def flush(self, reason, speech=None):
            return []

        async def finish(self, reason="finish", speech=None):
            return []

    table = {}
    for l in human_lines():
        said, there = l["reference"]["transcript"], "en" if l["src_lang"] == "ko" else "ko"
        table[said] = l["reference"]["translations"][there]
        table[table[said]] = said
        for a, b in ((said, table[said]), (table[said], said)):
            table.setdefault(first_sentence(a), first_sentence(b))

    @translators.register("m27_script")
    class ScriptedTranslator(Translator):
        async def translate(self, text, target_lang, source_lang=None, context=None, prefix=""):
            await asyncio.sleep(0.05)
            return table.get(text, text).removeprefix(prefix).strip(), source_lang or ""

    from app.__main__ import main as run_server

    run_server()


def letters(text):
    return "".join(c for c in text.lower() if c.isalnum())


def covered(wanted, heard):
    wanted, heard = letters(wanted), letters(heard)
    blocks = difflib.SequenceMatcher(None, wanted, heard, autojunk=False).get_matching_blocks()
    return sum(b.size for b in blocks if b.size > 1) / max(1, len(wanted))


def clock(value):
    total = 0.0
    for part in str(value).replace(",", ".").split(":"):
        total = total * 60 + float(part)
    return total


def summary(values):
    v = sorted(values)
    return "none" if not v else f"n={len(v)} median {st.median(v):.0f} p90 {v[int(.9 * (len(v) - 1))]:.0f} max {v[-1]:.0f}"


class Phone:
    def __init__(self, ws, mode, lines, script):
        import soundfile as sf
        from m21_echo_probe import DATA, ROOMS

        self.ws, self.mode, self.lines, self.script = ws, mode, lines, script
        self.room = sf.read(DATA / f"augment/room/{ROOMS['test'][A.room]}.wav")[0]
        rng = np.random.default_rng(27)
        self.mic = (0.0006 * rng.standard_normal(SR * 60 * 40)).astype(np.float32)
        self.sent = 0
        self.playback_end = 0.0
        self.spoken, self.pending, self.finals, self.early, self.starts = {}, set(), [], [], []
        self.failed, self.loops, self.loops_since_human, self.last_event = 0, [], 0, 0.0

    @property
    def now(self):
        return self.sent / SR

    def mix(self, samples, at_sec):
        at = max(self.sent, int(at_sec * SR))
        self.mic[at: at + samples.size] += samples
        return at / SR

    def note(self, start, end, text, language):
        if self.script is not None:
            with open(self.script, "a") as f:
                f.write(json.dumps(dict(start=start, end=end, text=text, language=language), ensure_ascii=False) + "\n")

    async def listen(self):
        from scipy.signal import resample_poly
        from m21_echo_probe import in_room, loudness, loudspeaker

        async for raw in self.ws:
            m = json.loads(raw)
            if m["type"] == "final":
                await self.on_final(m)
            elif m["type"] == "speech_failed":
                self.failed += 1
                self.pending.discard(m["utteranceId"])
            elif m["type"] == "speech":
                said = self.spoken[m["utteranceId"]]
                pcm = np.frombuffer(base64.b64decode(m["audio"]), np.int16).astype(np.float32) / 32768
                x = resample_poly(pcm, 2, 3)
                y, _ = await asyncio.to_thread(loudspeaker, x, np.random.default_rng(5))
                y = await asyncio.to_thread(in_room, y, self.room, 10.0)
                y = (y * A.human_level * 10 ** (A.echo_db / 20) / loudness(y)).astype(np.float32)
                start = max(self.now + 0.25, self.playback_end)
                if self.mode != "silent":
                    start = self.mix(y, start)
                said.setdefault("start", start)
                self.playback_end = start + x.size / SR
                if m["last"]:
                    self.pending.discard(m["utteranceId"])
                    if self.mode != "silent":
                        self.note(said["start"], self.playback_end, said["text"], said["language"])

    async def on_final(self, m):
        self.last_event = self.now
        row = dict(at=self.now, segment=m["segmentId"], end=clock(m["end"]), original=m["original"], translation=m["translation"])
        is_loop = False
        if m["original"].strip():
            recent = [s for s in self.spoken.values() if "start" in s and self.now - 25 < s["start"]]
            is_loop = any(covered(m["original"], s["text"]) >= 0.6 for s in recent)
            self.finals.append(row)
            if is_loop:
                self.loops.append(row)
                self.loops_since_human += 1
        else:
            self.early.append(row)
        if m["translation"].strip() and m["language"] != m["targetLang"] and self.loops_since_human <= LOOPS_SPOKEN:
            uid = f"u{len(self.spoken)}"
            self.spoken[uid] = dict(text=m["translation"], language=m["targetLang"])
            self.pending.add(uid)
            await self.ws.send(json.dumps(dict(type="speak", utteranceId=uid, text=m["translation"], language=m["targetLang"], rate=1.15)))

    async def stream(self):
        began = time.monotonic()
        while True:
            await asyncio.sleep(max(0, began + self.now - time.monotonic()))
            block = self.mic[self.sent: self.sent + STEP]
            self.sent += STEP
            await self.ws.send((np.clip(block, -1, 1) * 32767).astype(np.int16).tobytes())

    async def converse(self):
        rng = np.random.default_rng(3)
        for i, l in enumerate(self.lines):
            over = i % 4 == 3 and self.playback_end > self.now + 0.5
            at = max(self.now + 0.3, self.playback_end + (-1.2 if over else rng.uniform(0.5, 2.0)))
            at = self.mix(l["samples"], at)
            end = at + l["samples"].size / SR
            self.starts.append((at, end, over))
            self.note(at, end, l["reference"]["transcript"], l["src_lang"])
            self.loops_since_human = 0
            count = len(self.finals)
            while self.now < end:
                await asyncio.sleep(0.05)
            while self.now < end + 8 and (len(self.finals) == count or self.pending or self.now - self.last_event < 0.5):
                await asyncio.sleep(0.05)
        settle = max(self.now, self.playback_end) + 5
        while self.now < settle:
            await asyncio.sleep(0.05)


async def run(mode, lines):
    import websockets

    out = A.out / mode
    out.mkdir(parents=True, exist_ok=True)
    name, script, temporary = A.config, None, None
    entry = ["-m", "app"]
    if name is None:
        name, script = f"m27_echo_{A.port}", out / "script.jsonl"
        script.write_text("")
        temporary = ROOT / f"configs/pipelines/{name}.yml"
        temporary.write_text(FAKE)
        entry = [str(Path(__file__).resolve()), "--serve"]
    env = {**os.environ, "PYTHONPATH": "server:.", "STITY_SERVER__PORT": str(A.port), "STITY_SERVER__HOST": "127.0.0.1",
           "STITY_STITY__PIPELINE": name, "STITY_TTS__ENABLED": "true", "STITY_TTS__PYTHON_BIN": str(TTS_PY),
           "STITY_TTS__DROP_ECHO": str(mode != "off").lower(), "STITY_COPILOT__ENABLED": "true"}
    env.pop("CUDA_VISIBLE_DEVICES", None)
    if script is not None:
        env.update(M27_SCRIPT=str(script), CUDA_VISIBLE_DEVICES="")
    log = open(out / "server.log", "w")
    server = subprocess.Popen(["uv", "run", "--project", str(MAIN / "bench"), "--no-sync", "--with", "dependency-injector", "--with", "pyfiglet",
                               "--with", "qrcode", "python", "-u", *entry], cwd=ROOT, env=env, stdout=log, stderr=log, start_new_session=True)
    url = f"http://127.0.0.1:{A.port}/api/v1"
    try:
        for _ in range(400):
            await asyncio.sleep(1)
            if server.poll() is not None:
                sys.exit(f"the server died while starting; see {out / 'server.log'}")
            try:
                await asyncio.to_thread(urllib.request.urlopen, f"{url}/healthz")
                break
            except OSError:
                pass
        else:
            sys.exit("the server did not start in 400 s")
        async with websockets.connect(f"ws://127.0.0.1:{A.port}/api/v1/ws", max_size=None) as ws:
            await ws.send(json.dumps(dict(type="start", lang="ko", targetLang="en")))
            while (ready := json.loads(await ws.recv())).get("type") != "ready":
                pass
            if not ready["speech"]:
                sys.exit(f"the server has no speech; see {out / 'server.log'}")
            phone = Phone(ws, mode, lines, script)
            helpers = [asyncio.create_task(phone.listen()), asyncio.create_task(phone.stream())]
            talk = asyncio.create_task(phone.converse())
            await asyncio.wait([talk, *helpers], return_when=asyncio.FIRST_COMPLETED)
            for task in [talk, *helpers]:
                if task.done():
                    task.result()
            if not talk.done():
                sys.exit("the connection closed early")
            notes = await asyncio.to_thread(lambda: json.loads(urllib.request.urlopen(
                f"{url}/rooms/{ready['conversationId']}/notes?participant_id={ready['participantId']}&lang=en").read()))
            metrics = (await asyncio.to_thread(urllib.request.urlopen, f"{url}/metrics")).read().decode()
            for task in helpers:
                task.cancel()
    finally:
        os.killpg(server.pid, signal.SIGTERM)
        try:
            server.wait(20)
        except subprocess.TimeoutExpired:
            os.killpg(server.pid, signal.SIGKILL)
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return report(mode, phone, lines, notes, metrics, out)


def report(mode, phone, lines, notes, metrics, out):
    human, lags = [], []
    for i, (l, (start, end, over)) in enumerate(zip(lines, phone.starts)):
        until = (phone.starts[i + 1][0] if i + 1 < len(phone.starts) else phone.now) + 8
        near = [f for f in phone.finals if start < f["at"] < until and f not in phone.loops]
        share = covered(l["reference"]["transcript"], " ".join(f["original"] for f in near))
        human.append(dict(line=l["id"], over=over, share=round(share, 2), start=round(start, 2), end=round(end, 2)))
        mine = [f for f in near if covered(f["original"], l["reference"]["transcript"]) >= 0.6]
        if mine:
            lags.append((mine[-1]["at"] - end) * 1000)
    whole = {f["segment"] for f in phone.finals}
    stage = {k: float(v) for k, v in (r.rsplit(" ", 1) for r in metrics.splitlines() if r and r[0] != "#")}
    checks = stage.get('stity_stage_latency_ms_count{stage="echo_check"}', 0)
    result = dict(
        mode=mode, human_lines=len(human), talked_over=sum(h["over"] for h in human), spoken=len(phone.spoken), speech_failed=phone.failed,
        loops=len(phone.loops), lost=[h for h in human if h["share"] < 0.5], mean_share=round(st.mean(h["share"] for h in human), 3),
        orphan_early=[e["translation"] for e in phone.early if e["segment"] not in whole],
        line_end_to_final_ms=summary(lags), echo_checks=int(checks),
        echo_check_mean_ms=round(stage.get('stity_stage_latency_ms_sum{stage="echo_check"}', 0) / checks, 1) if checks else None,
        counters={k: int(v) for k, v in stage.items() if k.startswith(("stity_echo", "stity_spoken_early"))},
        note_lines=len(notes["transcript"]), load=os.getloadavg()[0])
    (out / "result.json").write_text(json.dumps(dict(result, human=human, finals=phone.finals, early=phone.early, loops=phone.loops,
                                                     spoken=list(phone.spoken.values())), ensure_ascii=False, indent=1))
    (out / "metrics.txt").write_text(metrics)
    print(json.dumps(result, ensure_ascii=False, indent=1), flush=True)
    return result


async def main():
    from m21_echo_probe import loudness

    lines = human_lines()[: A.lines]
    A.human_level = st.median(loudness(l["samples"]) for l in lines)
    results = [await run(mode, lines) for mode in A.modes.split(",")]
    print(f"\n{'mode':8}{'human':>6}{'lost':>6}{'loops':>7}{'dropped':>9}{'orphan early':>14}   line end to final, ms")
    for r in results:
        print(f"{r['mode']:8}{r['human_lines']:6}{len(r['lost']):6}{r['loops']:7}{r['counters'].get('stity_echo_dropped_total', 0):9}{len(r['orphan_early']):14}   {r['line_end_to_final_ms']}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--serve"]:
        serve()
    else:
        ap = argparse.ArgumentParser()
        ap.add_argument("--out", type=Path, required=True)
        ap.add_argument("--config")
        ap.add_argument("--lines", type=int, default=8)
        ap.add_argument("--modes", default="silent,off,on")
        ap.add_argument("--room", type=int, default=2)
        ap.add_argument("--echo-db", type=float, default=0.0)
        ap.add_argument("--port", type=int, default=18790)
        A = ap.parse_args()
        asyncio.run(main())
