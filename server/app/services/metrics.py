import threading

HIST_BUCKETS_MS = (10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 2500.0, 5000.0)
ROOM_GAUGES = (
    "active_rooms",
    "active_participants",
    "transcription_workers",
    "translation_workers",
    "degraded_translators",
    "fallback_calls",
    "speech_ready",
    "speech_queue",
    "recognizers_stalled",
    "audio_behind_sec",
    "translators_paused",
    "translation_behind_sec",
    "lines_waiting",
    "usage_unsaved",
    "usage_write_failures",
    "paid_calls_blocked",
)


class StageHistogram:
    def __init__(self) -> None:
        self.buckets = [0] * len(HIST_BUCKETS_MS)
        self.count = 0
        self.total = 0.0

    def add(self, ms: float) -> None:
        self.count += 1
        self.total += ms
        for index, bound in enumerate(HIST_BUCKETS_MS):
            if ms <= bound:
                self.buckets[index] += 1


class WaterfallMetrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stages: dict[str, StageHistogram] = {}
        self._counters: dict[str, int] = {}

    def observe_ms(self, stage: str, ms: float) -> None:
        with self._lock:
            self._stages.setdefault(stage, StageHistogram()).add(max(0.0, float(ms)))

    def inc(self, name: str, delta: int = 1) -> None:
        with self._lock:
            self._counters[name] = self._counters.get(name, 0) + int(delta)

    def render_prometheus(self, *, room_stats: dict | None = None) -> str:
        lines: list[str] = []
        with self._lock:
            if self._stages:
                lines.append("# HELP stity_stage_latency_ms Time spent in each server stage, in milliseconds.")
                lines.append("# TYPE stity_stage_latency_ms histogram")
            for stage, hist in sorted(self._stages.items()):
                for bound, count in zip(HIST_BUCKETS_MS, hist.buckets):
                    lines.append(f'stity_stage_latency_ms_bucket{{stage="{stage}",le="{bound:g}"}} {count}')
                lines.append(f'stity_stage_latency_ms_bucket{{stage="{stage}",le="+Inf"}} {hist.count}')
                lines.append(f'stity_stage_latency_ms_sum{{stage="{stage}"}} {hist.total:.3f}')
                lines.append(f'stity_stage_latency_ms_count{{stage="{stage}"}} {hist.count}')
            for name, value in sorted(self._counters.items()):
                lines.append(f"# TYPE {name} counter")
                lines.append(f"{name} {value}")
        for key in ROOM_GAUGES:
            if room_stats and key in room_stats:
                lines.append(f"# TYPE stity_{key} gauge")
                lines.append(f"stity_{key} {float(room_stats[key] or 0):.10g}")
        return "\n".join(lines) + "\n"


METRICS = WaterfallMetrics()
