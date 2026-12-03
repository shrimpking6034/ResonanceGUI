"""Closed-loop step-response analysis for the SMR FPGA PLL."""
from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares


@dataclass(frozen=True)
class PLLStepResponse:
    baseline_hz: float
    final_hz: float
    step_hz: float
    delay_step_turns: float
    dc_gain_hz_per_turn: float
    tau_s: float
    bandwidth_hz: float
    dead_time_s: float
    overshoot_percent: float
    settling_2pct_s: float
    noise_sigma_hz: float
    r_squared: float
    accepted: bool
    reasons: tuple[str, ...]
    drift_hz_per_s: float = 0.0
    samples_per_tau: float = 0.0
    tau_standard_error_s: float = float("nan")
    fit_window_s: float = float("nan")
    comparison_bandwidth_hz: float = float("nan")
    window_bandwidth_spread_fraction: float = float("nan")
    full_record_raw_overshoot_percent: float = float("nan")
    overshoot_bin_s: float = 0.0
    analysis_method: str = "full-record first-order fit; raw-sample peak"


def _mad_sigma(values: np.ndarray) -> float:
    median = float(np.median(values))
    return float(1.4826 * np.median(np.abs(values - median)))


def analyze_step_response(time_s, frequency_hz, *, step_time_s: float,
                          restore_time_s: float, delay_step_turns: float,
                          fit_window_s=None, transient_overshoot=False) -> PLLStepResponse:
    """Fit a delayed first-order response to a bounded PLL delay step."""
    t = np.asarray(time_s, dtype=float)
    y = np.asarray(frequency_hz, dtype=float)
    valid = np.isfinite(t) & np.isfinite(y)
    t, y = t[valid], y[valid]
    if len(t) < 30 or not np.all(np.diff(t) > 0):
        raise ValueError("step 응답에는 증가하는 시간축과 유효 샘플이 최소 30개 필요합니다.")
    if not t[0] < step_time_s < restore_time_s < t[-1]:
        raise ValueError("step 및 복귀 시간이 기록 구간 안에 있어야 합니다.")
    if not np.isfinite(delay_step_turns) or abs(delay_step_turns) < 1e-12:
        raise ValueError("delay step은 0이 아니어야 합니다.")

    pre = y[t < step_time_s]
    step_mask = (t >= step_time_s) & (t < restore_time_s)
    ts = t[step_mask] - step_time_s
    ys = y[step_mask]
    if fit_window_s is not None:
        if not np.isfinite(fit_window_s) or fit_window_s <= 0:
            raise ValueError("Invalid step fit window")
        keep = ts < fit_window_s
        ts, ys = ts[keep], ys[keep]
    if len(pre) < 10 or len(ys) < 20:
        raise ValueError("step 전후 측정 샘플이 부족합니다.")
    pre_tail = pre[max(0, len(pre) // 2):]
    steady = ys[max(0, int(0.75 * len(ys))):]
    baseline = float(np.median(pre_tail))
    final = float(np.median(steady))
    initial_step = final - baseline
    noise_sigma = _mad_sigma(pre_tail)
    dt = float(np.median(np.diff(t)))
    duration = float(ts[-1] - ts[0])
    tau0 = max(5.0 * dt, min(duration / 5.0, 0.1))

    def model(p):
        base, amplitude, log_tau, dead, drift = p
        tau = np.exp(log_tau)
        elapsed = np.maximum(0.0, ts - dead)
        return base + drift*ts + amplitude * (1.0 - np.exp(-elapsed / tau))

    scale = max(noise_sigma, abs(initial_step) * 0.02, np.finfo(float).eps)

    def residuals(p):
        return (model(p) - ys) / scale

    lower_tau = max(dt / 4.0, 1e-6)
    upper_tau = max(duration * 10.0, lower_tau * 10.0)
    result = least_squares(
        residuals,
        np.array([baseline, initial_step, np.log(tau0), 0.0, 0.0]),
        bounds=(
            [-np.inf, -np.inf, np.log(lower_tau), 0.0, -np.inf],
            [np.inf, np.inf, np.log(upper_tau), max(dt, 0.25 * duration), np.inf],
        ),
        loss="soft_l1", max_nfev=5000,
    )
    fitted = model(result.x)
    base_fit, amplitude, log_tau, dead, drift = map(float, result.x)
    tau = float(np.exp(log_tau))
    residual_power = float(np.sum((ys - fitted) ** 2))
    signal_power = float(np.sum((ys - np.mean(ys)) ** 2))
    r_squared = float(1.0 - residual_power / max(signal_power, np.finfo(float).tiny))
    direction = 1.0 if amplitude >= 0 else -1.0
    normalized = direction * (ys - base_fit - drift*ts) / max(abs(amplitude), np.finfo(float).tiny)
    raw_overshoot = max(0.0, float((np.max(normalized) - 1.0) * 100.0))
    overshoot = raw_overshoot
    bin_samples = 1
    if transient_overshoot:
        # A late isolated extreme is not evidence of transient ringing. Keep
        # raw peaks as diagnostics; resolve overshoot in <=tau/10 time bins
        # during the first six time constants. These are not independent
        # statistical observations or a confidence interval.
        bin_samples = max(1, int(min(.002, tau / 10) / dt))
        early = normalized[ts <= dead + 6*tau]
        blocks = len(early) // bin_samples
        if blocks:
            medians = np.median(early[:blocks*bin_samples].reshape(blocks, bin_samples), axis=1)
            overshoot = max(0.0, float((np.max(medians) - 1.0) * 100.0))
    bandwidth = float(1.0 / (2.0 * np.pi * tau))
    reasons = []
    tau_se = float("nan")
    try:
        covariance = np.linalg.pinv(result.jac.T @ result.jac) * (2*result.cost/max(1,len(ys)-5))
        tau_se = tau * float(np.sqrt(max(0,covariance[2,2])))
    except np.linalg.LinAlgError:
        pass
    if tau/dt < 3:
        reasons.append(f"시상수당 {tau/dt:.1f} samples로 전이 구간 시간 해상도가 부족합니다.")
    if np.isfinite(tau_se) and tau_se > .5*tau:
        reasons.append("시상수 추정 불확실성이 50%를 넘습니다.")
    if not result.success:
        reasons.append("응답 fitting이 수렴하지 않았습니다.")
    # Adjacent FPGA samples can be strongly correlated. The transient
    # assessment uses the measured baseline spread without a sqrt(N) claim.
    steady_uncertainty = noise_sigma if transient_overshoot else noise_sigma / np.sqrt(max(1, len(steady)))
    if abs(amplitude) <= max(0.01, 6.0 * steady_uncertainty):
        reasons.append("delay step에 대한 주파수 변화가 baseline noise와 구별되지 않습니다.")
    if not np.isfinite(r_squared) or r_squared < 0.80:
        reasons.append(f"1차 응답 적합도 R²={r_squared:.3f}가 0.80보다 낮습니다.")
    if tau >= 0.95 * upper_tau or tau <= 1.05 * lower_tau:
        reasons.append("응답 시상수가 fitting 경계에 있어 측정 구간 또는 샘플 속도가 부족합니다.")
    if overshoot > 20.0:
        reasons.append(f"overshoot {overshoot:.1f}%가 커서 1차 저역통과 응답으로 보기 어렵습니다.")

    return PLLStepResponse(
        baseline_hz=base_fit, final_hz=base_fit + amplitude,
        step_hz=amplitude, delay_step_turns=float(delay_step_turns),
        dc_gain_hz_per_turn=float(amplitude / delay_step_turns),
        tau_s=tau, bandwidth_hz=bandwidth, dead_time_s=dead,
        overshoot_percent=overshoot, settling_2pct_s=float(dead + 3.912 * tau),
        noise_sigma_hz=noise_sigma, r_squared=r_squared,
        accepted=not reasons, reasons=tuple(reasons),
        drift_hz_per_s=drift, samples_per_tau=tau/dt, tau_standard_error_s=tau_se,
        fit_window_s=float(ts[-1]), full_record_raw_overshoot_percent=raw_overshoot,
        overshoot_bin_s=bin_samples*dt if transient_overshoot else 0.0,
        analysis_method=("transient first-order fit; early time-bin median peak" if transient_overshoot else
                         "full-record first-order fit; raw-sample peak"),
    )


def analyze_fpga_step_response(time_s, frequency_hz, *, step_time_s,
                               restore_time_s, delay_step_turns):
    """Check an early transient against a longer window, retaining full data.

    A full-record fit seeds the window only. Window disagreement rejects the
    result instead of silently selecting the most favorable bandwidth.
    This measures phase-reference-to-frequency response, not the transfer
    function from an actual resonance-frequency disturbance.
    """
    args = dict(step_time_s=step_time_s, restore_time_s=restore_time_s,
                delay_step_turns=delay_step_turns)
    full = analyze_step_response(time_s, frequency_hz, **args)
    duration = restore_time_s-step_time_s
    window = min(duration, max(.4, full.dead_time_s + 8*full.tau_s))
    short = analyze_step_response(time_s, frequency_hz, **args,
                                 fit_window_s=window, transient_overshoot=True)
    longer = analyze_step_response(time_s, frequency_hz, **args,
                                  fit_window_s=min(duration, 1.5*window), transient_overshoot=True)
    spread = abs(short.bandwidth_hz-longer.bandwidth_hz)/min(short.bandwidth_hz,longer.bandwidth_hz)
    reasons = list(short.reasons)
    if not longer.accepted:
        reasons.append("Longer fit window failed: " + "; ".join(longer.reasons))
    if spread > .25:
        reasons.append(f"Fit-window bandwidth disagreement: {spread:.1%} exceeds 25%.")
    if duration < short.dead_time_s+6*short.tau_s:
        reasons.append("Step duration is too short to verify the transient tail.")
    return replace(short, accepted=not reasons, reasons=tuple(reasons),
                   comparison_bandwidth_hz=longer.bandwidth_hz,
                   window_bandwidth_spread_fraction=spread,
                   full_record_raw_overshoot_percent=full.full_record_raw_overshoot_percent)


def step_response_assessment(response, recovery, target_hz):
    """Separate model adequacy, two-direction agreement and target accuracy."""
    if not np.isfinite(target_hz) or target_hz <= 0:
        raise ValueError("Target bandwidth must be finite and positive")
    ratio = response.bandwidth_hz / target_hz
    reverse_ratio = recovery.bandwidth_hz / target_hz
    agreement = max(response.bandwidth_hz,recovery.bandwidth_hz)/min(response.bandwidth_hz,recovery.bandwidth_hz)
    valid = bool(response.accepted and recovery.accepted and agreement <= 1.5)
    return dict(model_accepted=valid, target_ratio=ratio,
                recovery_target_ratio=reverse_ratio, direction_ratio=agreement,
                target_bandwidth_met=bool(valid and .75 <= ratio <= 1.25 and .75 <= reverse_ratio <= 1.25),
                target_tolerance_fraction=.25,
                response_scope="phase-reference-to-frequency; resonance-disturbance response unverified")


def save_step_response(directory, time_s, frequency_hz, segment, result,
                       metadata=None) -> tuple[Path, Path, Path]:
    """Save raw response, fitted summary, and a review plot."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    backend = "HF2LI" if (metadata or {}).get("Backend") == "HF2LI" else "FPGA"
    stem = f"{backend.lower()}_pll_step_{datetime.now():%Y%m%d_%H%M%S}"
    csv_path = directory / f"{stem}.csv"
    json_path = directory / f"{stem}.json"
    png_path = directory / f"{stem}.png"
    payload = {**(metadata or {}), **asdict(result)}
    payload["reasons"] = list(result.reasons)
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        for key, value in payload.items():
            writer.writerow(["# Metadata", key, value])
        writer.writerow(["Time_s", "Frequency_Hz", "Segment"])
        writer.writerows(zip(time_s, frequency_hz, segment))
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = np.asarray(time_s, float)
    y = np.asarray(frequency_hz, float)
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    stride = max(1, len(t) // 6000)
    ax.plot(t[::stride], y[::stride], color="#1769d2", lw=1.0, label="Measured frequency")
    step_time = float((metadata or {}).get("step_time_s", 0.0))
    restore_time = float((metadata or {}).get("restore_time_s", t[-1]))
    fit_mask = (t >= step_time) & (t < restore_time)
    if np.isfinite(result.fit_window_s):
        fit_mask &= t <= step_time+result.fit_window_s
    tf = t[fit_mask]
    if len(tf):
        elapsed = np.maximum(0.0, tf - step_time - result.dead_time_s)
        fit_y = (result.baseline_hz + result.drift_hz_per_s*(tf-step_time)
                 + result.step_hz * (1.0 - np.exp(-elapsed / result.tau_s)))
        ax.plot(tf, fit_y, color="#d13b73", lw=2.0, label="First-order fit")
    ax.axvline(step_time, color="#d47b00", ls="--", lw=1,
               label="Phase setpoint step" if backend == "HF2LI" else "Delay step")
    ax.axvline(restore_time, color="#555", ls="--", lw=1, label="Restore")
    if np.isfinite(result.fit_window_s) and step_time+result.fit_window_s < restore_time-.01:
        ax.axvspan(step_time+result.fit_window_s, restore_time,
                   color="#777", alpha=.08, label="Outside primary fit window")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("PLL frequency (Hz)")
    ax.set_title(
        f"{backend} PLL step response: BW={result.bandwidth_hz:.3g} Hz, "
        f"tau={result.tau_s:.4g} s, R²={result.r_squared:.3f}")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.savefig(png_path, dpi=160)
    plt.close(fig)
    return csv_path, json_path, png_path
