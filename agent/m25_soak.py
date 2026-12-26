"""Full system soak: real server and models, real-time audio, server speech, one simulated translation outage.

usage: m25_soak.py --config PIPELINE --minutes 20 --outage-at 600 --outage-sec 15 --out DIR WAV...
The outage is a local relay to the translation API that accepts requests and never answers them.
"""
import argparse, asyncio, base64, json, os, signal, statistics as st, subprocess, sys, time, urllib.request, wave
from pathlib import Path
import httpx, uvicorn, websockets
from fastapi import FastAPI, Request, Response
from fastapi.responses import StreamingResponse

ROOT = Path(__file__).resolve().parent.parent
MAIN = Path(subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=ROOT, capture_output=True, text=True).stdout.strip()).parent
TTS_PY = MAIN / "core/components/transcription/cohere/.venv/bin/python"
UPSTREAM = "https://openrouter.ai/api/v1"

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True); ap.add_argument("--minutes", type=float, default=20)
ap.add_argument("--outage-at", type=float, default=600); ap.add_argument("--outage-sec", type=float, default=15)
ap.add_argument("--port", type=int, default=18770); ap.add_argument("--out", type=Path, required=True); ap.add_argument("--tts-mode", default="supertonic")
ap.add_argument("wavs", nargs="+")
A = ap.parse_args(); A.out.mkdir(parents=True, exist_ok=True)

relay = FastAPI(); down = asyncio.Event(); hung = 0
client = httpx.AsyncClient(timeout=60)

@relay.post("/v1/{path:path}")
async def forward(path: str, request: Request):
    global hung
    if down.is_set():
        hung += 1
        await asyncio.sleep(60)
        return Response(status_code=504)
    body = await request.body()
    headers = {k: v for k, v in request.headers.items() if k.lower() in ("authorization", "content-type")}
    up = await client.send(client.build_request("POST", f"{UPSTREAM}/{path}", content=body, headers=headers), stream=True)
    async def chunks():
        try:
            async for part in up.aiter_bytes(): yield part
        finally: await up.aclose()
    return StreamingResponse(chunks(), status_code=up.status_code, media_type=up.headers.get("content-type"))

def tree(pid):
    kids = subprocess.run(["pgrep", "-P", str(pid)], capture_output=True, text=True).stdout.split()
    return [pid] + [p for k in kids for p in tree(int(k))]
def rss_mb(pid):
    total = 0
    for p in tree(pid):
        try: total += int(next(l for l in open(f"/proc/{p}/smaps_rollup") if l.startswith("Pss:")).split()[1]) / 1024
        except (OSError, StopIteration): pass
    return round(total)
def seconds(clock):
    total = 0.0
    for part in str(clock).replace(",", ".").split(":"): total = total * 60 + float(part)
    return total
def gpu_mb(): return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()[0])
def pcts(v): 
    v = sorted(v); return "none" if not v else f"n={len(v)} median {st.median(v):.0f} p90 {v[int(.9 * (len(v) - 1))]:.0f} max {v[-1]:.0f}"

async def main():
    port = A.port
    text = (ROOT / f"configs/pipelines/{A.config}.yml").read_text()
    name = f"m25_soak_{port}"; tmp = ROOT / f"configs/pipelines/{name}.yml"
    if UPSTREAM in text:
        assert text.count("    name: api\n") == 1, "cannot tell where to put the cost log"
        text = text.replace(UPSTREAM, f"http://127.0.0.1:{port + 1}/v1").replace("    name: api\n", f"    name: api\n    usage_path: {MAIN / 'translation_usage.jsonl'}\n")
    else: print("this pipeline calls no translation API; the outage does nothing")
    tmp.write_text(text)
    server = uvicorn.Server(uvicorn.Config(relay, port=port + 1, log_level="warning")); asyncio.create_task(server.serve())
    env = {**os.environ, "PYTHONPATH": "server:.", "STITY_SERVER__PORT": str(port), "STITY_SERVER__HOST": "127.0.0.1", "STITY_STITY__PIPELINE": name, "STITY_TTS__ENABLED": "true",
           "STITY_TTS__MODE": A.tts_mode, "STITY_TTS__PYTHON_BIN": str(TTS_PY), "STITY_COPILOT__ENABLED": "true", "STITY_AUDIO_HINTS__ENABLED": "true"}
    log = open(A.out / "server.log", "w")
    proc = subprocess.Popen(["uv", "run", "--project", str(MAIN / "bench"), "--no-sync", "--with", "dependency-injector", "--with", "pyfiglet", "--with", "qrcode", "python", "-u", "-m", "app"],
                            cwd=ROOT, env=env, stdout=log, stderr=log, start_new_session=True)
    try:
        for _ in range(300):
            await asyncio.sleep(1)
            if proc.poll() is not None: sys.exit("server died while starting; see server.log")
            try: await asyncio.to_thread(urllib.request.urlopen, f"http://127.0.0.1:{port}/api/v1/healthz"); break
            except OSError: pass
        else: sys.exit("server did not start in 300 s")
        await run(port, proc)
    finally:
        os.killpg(proc.pid, signal.SIGTERM)
        try: proc.wait(20)
        except subprocess.TimeoutExpired: os.killpg(proc.pid, signal.SIGKILL)
        tmp.unlink(missing_ok=True)

async def run(port, proc):
    pcm = b""
    for f in A.wavs:
        with wave.open(f) as w: assert (w.getframerate(), w.getnchannels()) == (16000, 1); pcm += w.readframes(w.getnframes()) + bytes(32000)
    pcm = pcm[: int(A.minutes * 60 * 32000)]; total = len(pcm) / 32000
    msgs = open(A.out / "messages.jsonl", "w"); usage = open(A.out / "resources.jsonl", "w")
    finals, asked, first, done, failed, hints, partials = [], {}, {}, set(), {}, [], 0
    waiting, busy = [], None
    async with websockets.connect(f"ws://127.0.0.1:{port}/api/v1/ws", max_size=None) as ws:
        await ws.send(json.dumps(dict(type="start", lang="ko", targetLang="en")))
        while (ready := json.loads(await ws.recv())).get("type") != "ready": pass
        print("ready", {k: ready[k] for k in ("speech", "recording")}, f"audio {total:.0f} s", flush=True)
        t0 = time.monotonic(); now = lambda: time.monotonic() - t0
        async def speak_next():
            nonlocal busy
            if busy is None and waiting:
                busy, text, lang = waiting.pop(0); asked[busy] = now()
                await ws.send(json.dumps(dict(type="speak", utteranceId=busy, text=text[:400], language=lang, rate=1.15)))
        async def listen():
            nonlocal busy, partials
            async for raw in ws:
                m = json.loads(raw); at = round(now(), 3); kind = m["type"]
                if kind == "partial": partials += 1; continue
                if kind == "speech":
                    first.setdefault(m["utteranceId"], at)
                    m["audio"] = f"{len(base64.b64decode(m['audio'])) / 48000:.2f}s"
                    if m["last"]: done.add(m["utteranceId"]); busy = None
                elif kind == "speech_failed": failed[m["utteranceId"]] = m["reason"]; busy = None
                elif kind == "audio_hint": hints.append((at, m["hint"]))
                elif kind == "final":
                    finals.append((at, m))
                    if m["translation"].strip() and not m.get("unclear"): waiting.append((f"u{len(finals)}", m["translation"], m["targetLang"])); del waiting[:-6]
                msgs.write(json.dumps({"at": at, **m}, ensure_ascii=False) + "\n"); msgs.flush()
                await speak_next()
        async def watch():
            while True:
                r = dict(at=round(now()), pss_mb=await asyncio.to_thread(rss_mb, proc.pid), gpu_mb=await asyncio.to_thread(gpu_mb), load=os.getloadavg()[0], finals=len(finals))
                usage.write(json.dumps(r) + "\n"); usage.flush()
                if r["at"] % 60 < 10: print(r, flush=True)
                await asyncio.sleep(10)
        async def outage():
            await asyncio.sleep(A.outage_at); down.set(); print(f"translation API stops answering at {now():.0f} s", flush=True)
            await asyncio.sleep(A.outage_sec); down.clear(); print(f"translation API answers again at {now():.0f} s, {hung} requests left hanging", flush=True)
        tasks = [asyncio.create_task(t()) for t in (listen, watch, outage)]
        for i in range(0, len(pcm), 3200):
            await asyncio.sleep(max(0, i / 32000 - now())); await ws.send(pcm[i:i + 3200])
        await ws.send('{"type":"finish"}'); await asyncio.sleep(12)
        notes = await asyncio.to_thread(lambda: urllib.request.urlopen(f"http://127.0.0.1:{port}/api/v1/rooms/{ready['conversationId']}/notes?participant_id={ready['participantId']}&lang=en").read())
        metrics = (await asyncio.to_thread(urllib.request.urlopen, f"http://127.0.0.1:{port}/api/v1/metrics")).read().decode()
        crashed = [t for t in tasks if t.done() and not t.cancelled() and t.exception()]
        for t in tasks: t.cancel()
        for t in crashed: print("CLIENT TASK FAILED", repr(t.exception()))
    (A.out / "metrics.txt").write_text(metrics); (A.out / "notes.json").write_bytes(notes)
    lag = lambda keep: pcts([(at - seconds(m["end"])) * 1000 for at, m in finals if keep(at)])
    inside = lambda at: A.outage_at <= at <= A.outage_at + A.outage_sec + 5
    empty = [m for _, m in finals if m["original"].strip() and not m["translation"].strip() and m["language"] != m["targetLang"]]
    res = [json.loads(l) for l in open(A.out / "resources.jsonl")]
    print(f"finals {len(finals)}, partials {partials}, finals with no translation {len(empty)}")
    print("line shown after its audio, ms:", lag(lambda at: not inside(at)), "| during outage:", lag(inside))
    print("longest gap between finals, s:", round(max((b[0] - a[0] for a, b in zip(finals, finals[1:])), default=0), 1))
    print("speech asked", len(asked), "finished", len(done), "failed", {r: list(failed.values()).count(r) for r in set(failed.values())}, "| first audio ms:", pcts([(first[u] - asked[u]) * 1000 for u in first]))
    print("hints", hints[:10]); print("memory MB at 1 min, middle, end:", [res[i]["pss_mb"] for i in (min(6, len(res) - 1), len(res) // 2, -1)], "GPU MB max", max(r["gpu_mb"] for r in res), "load median", st.median(r["load"] for r in res))
    print("\n".join(l for l in metrics.splitlines() if l[:1] != "#" and "bucket" not in l))
    log = (A.out / "server.log").read_text(); print("server log: errors", log.count("ERROR"), "warnings", log.count("WARNING"), "tracebacks", log.count("Traceback"))

asyncio.run(main())
