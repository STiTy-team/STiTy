from collections import deque
import threading

DEFAULT_STAGES = ("vad", "asr", "risk", "mt", "tts", "e2e")
HIST_BUCKETS_MS = (10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 2500.0, 5000.0)


class WaterfallMetrics:
    def __init__(self, *, max_samples: int = 512):
        self._lock = threading.Lock()
        self._max_samples = max(16, int(max_samples))
        self._samples: dict[str, deque[float]] = {s: deque(maxlen=self._max_samples) for s in DEFAULT_STAGES}
        self._counts: dict[str, int] = {s: 0 for s in DEFAULT_STAGES}
        self._sums: dict[str, float] = {s: 0.0 for s in DEFAULT_STAGES}
        self._counters: dict[str, int] = {
            "stity_unclear_turns_total": 0,
            "stity_overlap_events_total": 0,
            "stity_echo_suppressed_total": 0,
            "stity_barge_in_total": 0,
            "stity_tts_synthesized_total": 0,
            "stity_fallback_calls_total": 0,
            "stity_quiet_alerts_total": 0,
        }

    def observe_ms(self, stage: str, ms: float) -> None:
        val = max(0.0, float(ms))
        with self._lock:
            buf = self._samples.setdefault(stage, deque(maxlen=self._max_samples))
            buf.append(val)
            self._counts[stage] = self._counts.get(stage, 0) + 1
            self._sums[stage] = self._sums.get(stage, 0.0) + val

    def inc(self, name: str, delta: int = 1) -> None:
        with self._lock:
            self._counters[name] = self._counters.get(name, 0) + int(delta)

    def render_prometheus(self, *, room_stats: dict | None = None) -> str:
        lines: list[str] = []
        with self._lock:
            for stage in sorted(self._counts):
                vals = list(self._samples.get(stage) or ())
                lines.append(f"# HELP stity_stage_latency_ms Latency waterfall for stage {stage} in milliseconds.")
                lines.append(f"# TYPE stity_stage_latency_ms histogram")
                for b in HIST_BUCKETS_MS:
                    c = sum(1 for v in vals if v <= b)
                    lines.append(f'stity_stage_latency_ms_bucket{{stage="{stage}",le="{b:g}"}} {c}')
                lines.append(f'stity_stage_latency_ms_bucket{{stage="{stage}",le="+Inf"}} {len(vals)}')
                lines.append(f'stity_stage_latency_ms_count{{stage="{stage}"}} {self._counts[stage]}')
                lines.append(f'stity_stage_latency_ms_sum{{stage="{stage}"}} {self._sums[stage]:.3f}')
            for name in sorted(self._counters):
                lines.append(f"# TYPE {name} counter")
                lines.append(f"{name} {self._counters[name]}")
        if room_stats:
            for key in (
                "active_rooms",
                "active_participants",
                "transcription_workers",
                "translation_workers",
                "degraded_translators",
                "fallback_calls",
            ):
                if key in room_stats:
                    mname = f"stity_{key}"
                    lines.append(f"# TYPE {mname} gauge")
                    lines.append(f"{mname} {int(room_stats[key] or 0)}")
        return "\n".join(lines) + "\n"


METRICS = WaterfallMetrics()
