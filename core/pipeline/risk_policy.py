from dataclasses import dataclass
import math


def _clip01(value: float) -> float:
    return 0.0 if value <= 0.0 else (1.0 if value >= 1.0 else float(value))


@dataclass(frozen=True)
class RiskSignals:
    inv_margin: float = 0.0
    inv_confidence: float = 0.0
    divergence: float = 0.0
    edge_prox: float = 0.0
    disagreement: float = 0.0
    overlap_prob: float = 0.0
    acoustic_risk: float = 0.0
    freshness: float = 0.0

    def as_tuple(self) -> tuple[float, ...]:
        return (
            _clip01(self.inv_margin),
            _clip01(self.inv_confidence),
            _clip01(self.divergence),
            _clip01(self.edge_prox),
            _clip01(self.disagreement),
            _clip01(self.overlap_prob),
            _clip01(self.acoustic_risk),
            _clip01(self.freshness),
        )


def signals_from_raw(
    *,
    min_margin: float = 4.0,
    mean_logprob: float = 0.0,
    divergence: float = 0.0,
    edge_dist_sec: float = 1.5,
    agreement_count: int = 3,
    overlap_prob: float = 0.0,
    acoustic_risk: float = 0.0,
    word_age_sec: float = 1.5,
) -> RiskSignals:
    return RiskSignals(
        inv_margin=1.0 - _clip01(min_margin / 4.0),
        inv_confidence=_clip01(-mean_logprob / 0.8),
        divergence=_clip01(divergence),
        edge_prox=1.0 - _clip01(edge_dist_sec / 1.5),
        disagreement=1.0 - _clip01(agreement_count / 3.0),
        overlap_prob=_clip01(overlap_prob),
        acoustic_risk=_clip01(acoustic_risk),
        freshness=1.0 - _clip01(word_age_sec / 1.5),
    )


DEFAULT_WEIGHTS = (0.833, 0.665, 0.612, 0.525, 0.583, 0.85, 0.60, 0.446)
DEFAULT_BIAS = -3.205


class MonotonicRiskPolicy:
    def __init__(
        self,
        *,
        weights: tuple[float, ...] = DEFAULT_WEIGHTS,
        bias: float = DEFAULT_BIAS,
        tau_tts: float = 0.1838,
        tau_caption: float = 0.35,
        tau_draft: float = 0.65,
        lam: float = 1.0,
    ):
        if len(weights) != 8:
            raise ValueError("Expected 8 monotonic weights")
        self.weights = tuple(max(0.0, float(w)) for w in weights)
        self.bias = float(bias)
        self.lam = max(0.25, float(lam))
        self.tau_tts = _clip01(tau_tts / self.lam)
        self.tau_caption = max(self.tau_tts, _clip01(tau_caption / self.lam))
        self.tau_draft = max(self.tau_caption, _clip01(tau_draft / self.lam))

    def logit(self, signals: RiskSignals) -> float:
        xs = signals.as_tuple()
        return self.bias + sum(w * x for w, x in zip(self.weights, xs))

    def score(self, signals: RiskSignals) -> float:
        z = max(-20.0, min(20.0, self.logit(signals)))
        return 1.0 / (1.0 + math.exp(-z))

    def decide(self, signals: RiskSignals, *, has_repair_contradiction: bool = False) -> str:
        if has_repair_contradiction:
            return "spoken_repair"
        r = self.score(signals)
        if r <= self.tau_tts:
            return "spoken_tts"
        if r <= self.tau_caption:
            return "solid_caption"
        if r <= self.tau_draft:
            return "grey_draft"
        return "wait"


def conformal_threshold(risks: list[float], errors: list[int], *, alpha: float = 0.05) -> float:
    bad_risks = sorted(float(r) for r, e in zip(risks, errors) if e == 1)
    if not bad_risks:
        return 1.0
    n = len(bad_risks)
    idx = max(0, min(n - 1, int(math.floor((n + 1) * alpha)) - 1))
    return round(bad_risks[idx], 4)
