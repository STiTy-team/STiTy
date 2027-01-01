import asyncio
from argparse import Namespace
from dataclasses import asdict
from pathlib import Path

from core.errors import STiTyError
from core.utils import audio
from core.utils import cli, clock, env, logging, stream
from core.utils.json import JsonlWriter, read_jsonl, write_jsonl
from core.utils.paths import get_project_root

from . import augment, notify, registry, shared_configs, source, store
from .gpu_usage import GpuSampler
from .settings import BenchSettings
from .metrics.common import transcribed, translated
from .metrics import score
from .metrics.translation import translation_sentences
from . import dataset as datasets
from . import report
from core.pipeline import build as build_pipeline


log = logging.getLogger(__name__)


CHUNK_SIZE_MS = 200
TRAILING_SILENCE_MS = 4000


def _row(item, *, status: str, **fields) -> dict:
    return {
        **asdict(item),
        "status": status,
        "audio_sec": 0.0,
        "compute_sec": 0.0,
        "transcription_output": "",
        "records": [],
        **fields,
    }


async def _stream_item(
    pipeline, augmenter, item, cfg, languages: list[str], *, paced: bool
) -> dict:
    try:
        samples = audio.load_window(item.audio, offset=item.offset, duration=item.duration_sec)
        samples, augmented = augmenter.apply(
            samples, key=augment.item_key(cfg.dataset.name, item.id)
        )
    except STiTyError as e:
        stream.start_clock()
        stream.record("item_error", error="audio_load_failed", detail=str(e))
        return _row(item, status="error", error=str(e))

    audio_sec = len(samples) / audio.SAMPLING_RATE
    pcm = audio.to_pcm_bytes(samples) + audio.silence_bytes(TRAILING_SILENCE_MS)
    records, compute_sec, heard_sec = [], 0.0, 0.0

    async def run(step) -> None:
        nonlocal compute_sec
        started = clock.monotonic()
        produced = await step
        compute_sec += clock.elapsed_since(started)
        records.extend(stream.record(made.type, **asdict(made)) for made in produced)

    stream.start_clock()
    stream.record(
        "item_open",
        audio_sec=round(audio_sec, 3),
        src_lang=item.src_lang,
        target_lang=cfg.target,
        augment=augmented,
    )
    pipeline.start(languages=list(item.languages) or languages, target_lang=cfg.target, own_lang=cfg.lang)
    try:
        async for chunk in audio.stream_realtime(pcm, chunk_ms=CHUNK_SIZE_MS, paced=paced):
            silence = heard_sec >= audio_sec
            heard_sec += len(chunk) / 2 / audio.SAMPLING_RATE
            stream.audio_position(heard_sec)
            await run(pipeline.listen(chunk))
            stream.record("chunk", silence=silence)
        await run(pipeline.finish())
    finally:
        stream.stop_clock()
        stream.audio_position(None)
    stream.record("item_close")

    transcription_output = " ".join(record["original"].strip() for record in transcribed(records))
    return _row(
        item,
        status="ok",
        audio_sec=round(audio_sec, 3),
        compute_sec=round(compute_sec, 4),
        transcription_output=transcription_output.strip(),
        records=records,
        augment=augmented,
    )


def score_item(row: dict, cfg) -> dict:
    if row.get("status") == "ok":
        row.update(score.score_row(row, cfg.target, cfg.dataset.r2norm))
    return row


def score_run(rows, cfg, gpu: GpuSampler) -> tuple[dict, dict]:
    scores, unavailable = score.score_run(rows, cfg.target, cfg.dataset.r2norm)
    unavailable["comet"] = "scored separately by python -m bench.metrics.comet"
    gpu_scores, gpu_unavailable = gpu.scores()
    return {**scores, **gpu_scores}, {**unavailable, **gpu_unavailable}


def write_comet_inputs(rows, cfg, path: Path) -> None:
    write_jsonl(path, translation_sentences(rows, cfg.target))


async def _run(cfg, dataset, pipeline, augmenter, writer, *, paced: bool) -> None:
    current_group = None
    await pipeline.load()
    for index, item in enumerate(dataset.items, start=1):
        stream.bind(item=item.id, session=item.group)
        if item.group != current_group:
            current_group = item.group
            stream.record("session_open", group=item.group)
        row = await _stream_item(pipeline, augmenter, item, cfg, dataset.languages, paced=paced)
        row = score_item(row, cfg)
        writer.write(row)
        log.info(
            "[ITEM] %d/%d %s wer=%s segments=%d",
            index,
            len(dataset.items),
            item.id,
            "-" if row.get("wer") is None else f"{row['wer']:.3f}",
            len(translated(row.get("records") or [])),
        )


RUN_FILES = (
    "events.jsonl",
    "items.jsonl",
    "summary.json",
    "comet_inputs.jsonl",
    "comet_scores.jsonl",
    store.GPU_TIMELINE,
    store.SHARED_MARKER,
)


def reset_run_dir(run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    for name in RUN_FILES:
        (run_dir / name).unlink(missing_ok=True)


def main(args: Namespace) -> None:
    settings = BenchSettings.load()
    cfg = shared_configs.load_for_run(
        args.config, args.dataset, settings.bucket(), queued_job=settings.stity_job_id is not None
    )
    if args.print_run_dir:
        print(
            cfg.run_dir.relative_to(Path.cwd())
            if cfg.run_dir.is_relative_to(Path.cwd())
            else cfg.run_dir
        )
        return
    code = {"commit": source.clean_commit(get_project_root())}
    data_root = settings.stity_data_root
    dataset = datasets.load(cfg.dataset, data_root)
    augmenter = augment.build(cfg.augment, data_root=data_root)
    pipeline = build_pipeline(cfg)

    registry.check(cfg.identity, dataset.manifest_sha256, bucket=settings.bucket())

    started = clock.now()
    timer = clock.monotonic()
    run_dir = cfg.run_dir
    reset_run_dir(run_dir)

    stream.attach(run_dir / "events.jsonl")
    stream.bind(run=cfg.name)
    stream.record(
        "run_open",
        name=cfg.name,
        dataset=dataset.name,
        n_items=len(dataset.items),
        n_sessions=dataset.n_sessions,
        started_at=started.isoformat(),
        config=cfg.raw,
        identity=cfg.identity,
        manifest_sha256=dataset.manifest_sha256,
        source=code,
    )

    status, failure = "ok", None
    writer = JsonlWriter(run_dir / "items.jsonl")
    paced = settings.stity_bench_pace == "realtime"
    gpu = GpuSampler(run_dir / store.GPU_TIMELINE).start()
    try:
        asyncio.run(_run(cfg, dataset, pipeline, augmenter, writer, paced=paced))
    except KeyboardInterrupt:
        log.warning("[INTERRUPTED] scoring what was written so far")
        status = "degraded"
    except STiTyError as e:
        status, failure = "failed", e
    finally:
        writer.close()
        gpu.stop()
        asyncio.run(pipeline.close())
    rows = list(read_jsonl(writer.path))

    stream.bind(item="", session="")
    stream.record("run_close", n_rows=len(rows), status=status)

    write_comet_inputs(rows, cfg, run_dir / "comet_inputs.jsonl")
    report.write_all(
        cfg=cfg,
        dataset=dataset,
        scores=score_run(rows, cfg, gpu),
        rows=rows,
        status=status,
        started=started,
        wall_sec=clock.elapsed_since(timer),
        run_dir=run_dir,
        pacing={
            "pace": settings.stity_bench_pace,
            "chunk_size_ms": CHUNK_SIZE_MS,
            "trailing_silence_ms": TRAILING_SILENCE_MS,
        },
        failure=None if failure is None else str(failure),
        source=code,
    )
    if failure is not None:
        raise failure


if __name__ == "__main__":
    args = cli.parse(
        [
            {
                "name": "config",
                "help": "파이프라인 설정 이름(S3 에서 읽는다) 또는 .yml 파일 경로",
            },
            {
                "name": "dataset",
                "help": "데이터셋 설정 이름(S3 에서 읽는다) 또는 .yml 파일 경로",
            },
            {
                "name": "print-run-dir",
                "action": "store_true",
                "default": False,
                "help": "돌리지 않고 이 실행의 결과 디렉토리(bench/runs/<데이터셋>/<파이프라인>)만 출력한다",
            },
        ],
        prog="python -m bench",
        description="STiTy 벤치마크",
    )
    env.load()
    logging.configure(show_speech=True)

    try:
        main(args)
    except Exception as e:
        notify.failure(e, pipeline=args.config, dataset=args.dataset)
        if not isinstance(e, STiTyError):
            raise
        log.error("[FAILED] %s", e)
        raise SystemExit(e.exit_code)
