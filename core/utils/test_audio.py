import asyncio

from core.utils import audio


def _chunks(pcm: bytes, *, paced: bool) -> list[bytes]:
    async def collect() -> list[bytes]:
        return [c async for c in audio.stream_realtime(pcm, chunk_ms=200, paced=paced)]

    return asyncio.run(collect())


def test_unpaced_stream_yields_the_same_chunks_without_waiting(monkeypatch):
    pcm = audio.silence_bytes(700)
    paced = _chunks(pcm, paced=True)

    async def no_sleep(_):
        raise AssertionError("unpaced stream slept")

    monkeypatch.setattr(audio.asyncio, "sleep", no_sleep)
    assert _chunks(pcm, paced=False) == paced
    assert [len(c) for c in paced] == [6400, 6400, 6400, 3200]
