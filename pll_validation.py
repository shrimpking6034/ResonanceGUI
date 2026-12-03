"""Serializable PLL peak-validation policy and acquisition-aware stability metrics."""
from dataclasses import dataclass, asdict
import math
import numpy as np


@dataclass(frozen=True)
class PLLValidationSettings:
    timeout_s: float = 30.
    window_s: float = 4.
    range_limit_fraction: float = .003
    projected_drift_limit_fraction: float = .01
    scan_drift_limit_fraction: float = .01
    search_timeout_s: float = 180.
    minimum_observations: int = 5

    def validate(self):
        for name, low, high in (("timeout_s", 5, 600), ("window_s", 1, 60),
                               ("search_timeout_s", 30, 3600),
                               ("range_limit_fraction", .00001, .1),
                               ("projected_drift_limit_fraction", .00001, .2),
                               ("scan_drift_limit_fraction", .00001, .2)):
            value = getattr(self, name)
            if not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f"Invalid PLL validation setting: {name}")
        if self.timeout_s < self.window_s or self.search_timeout_s <= self.timeout_s:
            raise ValueError("전체 탐색 제한 > 안정화 대기 제한 >= 최소 관측 시간이 필요합니다.")
        if not isinstance(self.minimum_observations, int) or not 5 <= self.minimum_observations <= 100:
            raise ValueError("At least five observations are required")

    def to_dict(self):
        return asdict(self)


def stability_reason_text(reason):
    labels = {
        "stable": "안정화 통과",
        "insufficient_observations": "관측값 부족",
        "insufficient_duration": "관측시간 부족",
        "range_exceeded": "진폭 변동폭 기준 초과",
        "projected_drift_exceeded": "예상 드리프트 기준 초과"}
    return ", ".join(labels.get(part,part) for part in reason.split(","))


def stability_metrics(samples, settings, scan_duration_s):
    """Include both a full elapsed window and enough measured observations."""
    elapsed = samples[-1]["elapsed_s"]
    boundary = max((i for i, s in enumerate(samples)
                    if s["elapsed_s"] <= elapsed-settings.window_s), default=0)
    first = min(boundary, max(0, len(samples)-settings.minimum_observations))
    recent = samples[first:]
    duration = recent[-1]["elapsed_s"]-recent[0]["elapsed_s"]
    report = dict(observation_count=len(recent), observed_window_s=duration,
                  metrics_computed=False, accepted=False, reason="insufficient_observations")
    if len(recent) < settings.minimum_observations:
        return report
    if duration < settings.window_s:
        report["reason"] = "insufficient_duration"
        return report
    t = np.array([s["elapsed_s"] for s in recent])
    a = np.array([s["amplitude_counts"] for s in recent])
    median = float(np.median(a))
    span = float(np.ptp(a)/median)
    slope = float(np.polyfit(t-t[0], a, 1)[0]/median)
    projected = abs(slope)*scan_duration_s
    failed = []
    if span > settings.range_limit_fraction:
        failed.append("range_exceeded")
    if projected > settings.projected_drift_limit_fraction:
        failed.append("projected_drift_exceeded")
    report.update(metrics_computed=True, range_fraction=span, slope_fraction_per_s=slope,
                  projected_drift_fraction=projected,
                  six_repeatability_fraction=6*max(s["amplitude_uncertainty_counts"] for s in recent)/median,
                  accepted=not failed, reason=",".join(failed) if failed else "stable")
    return report
