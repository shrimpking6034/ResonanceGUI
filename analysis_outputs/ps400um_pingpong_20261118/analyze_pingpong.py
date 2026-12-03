"""Reproduce the PS400 mode-7 transit figures and summary tables."""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


OUTPUT = Path(__file__).resolve().parent
ROOT = OUTPUT.parents[1]
sys.path.insert(0, str(ROOT))
from live_particle_peaks import calibrate_peak_detector, detect_peak_trains
from live_savgol import filter_frequency_ms
from particle_review_core import Settings

INPUTS = {
    "Run 1": "raw_20261118_172530_PS400um_autopingpong.csv",
    "Run 2": "raw_20261118_172530_PS400um_autopingpong_2.csv",
}
DIRECTIONS = ("A to B", "B to A")
COLORS = {"A to B": "#0072B2", "B to A": "#B84A00"}
RUN_COLORS = {"Run 1": "#B8D5E4", "Run 2": "#32647E"}
PHASE = np.linspace(-.15, 1.15, 521)
METRICS = {
    "transit_time_s": "Transit time (s)",
    "dip_depth_hz": "Dip depth (Hz)",
    "peak_prominence_hz": "Maximum detector peak prominence (Hz)",
    "peak_spacing_s": "Median inter-peak spacing (s)",
    "dip_area_hz_s": "Signed dip area (Hz s)",
    "baseline_rmse_hz": "Baseline shoulder RMSE (Hz)",
}


def read_run(run, name):
    columns = ["Time_s", "Frequency_Hz", "PressureCommand_A_V", "PressureCommand_B_V"]
    source = pd.read_csv(ROOT / name, usecols=columns, comment="#")
    t, raw, a, b = (source[key].to_numpy() for key in columns)
    f, window = filter_frequency_ms(t, raw, enabled=True, window_ms=10., polyorder=4)
    guard = (window // 2) * np.median(np.diff(t))
    blank = t < 8
    thresholds = calibrate_peak_detector(t[blank], f[blank], Settings(reference_start=.6, reference_end=7.4),
                                         guard)
    detected = detect_peak_trains(t, f, Settings(), thresholds, 7, after_s=8, edge_guard_s=guard)
    dt = np.median(np.diff(t))
    cuts = np.flatnonzero(np.r_[True, (np.diff(a) != 0) | (np.diff(b) != 0) | (np.diff(t) > 1.5 * dt)])
    rows, waveforms = [], []
    for event in detected:
        start, end = event["event_start_s"], event["event_end_s"]
        left, right = np.searchsorted(t, [start, end], side="left")
        sign = np.sign(a[left] - b[left])
        segment = np.searchsorted(cuts, [left, right], side="right")
        if not np.isfinite(sign) or sign == 0 or segment[0] != segment[1]:
            continue
        duration = end - start
        period = event["peak_spacing_s"]
        row = dict(run=run, event_id=len(rows) + 1, direction=DIRECTIONS[int(sign < 0)],
                   start_s=start, end_s=end, transit_time_s=duration, peak_spacing_s=period,
                   peak_prominence_hz=event["depth_hz"], ao0_v=a[left], ao1_v=b[left],
                   dip_depth_hz=np.nan, dip_area_hz_s=np.nan, baseline_rmse_hz=np.nan,
                   baseline_status="supported")
        rows.append(row)

        # Use separate exterior shoulders, keeping the full dip out of the baseline fit.
        outer_s = max(1.25 * period, .16 * duration)
        lo, hi = np.searchsorted(t, [start - outer_s, end + outer_s], side="left")
        segments = np.searchsorted(cuts, [lo, hi], side="right")
        if lo == 0 or hi >= len(t) or segments[0] != segments[1]:
            row["baseline_status"] = "shoulder crosses a pressure change, gap or recording edge"
            continue
        x = (t[lo:hi] - start) / duration
        y = f[lo:hi] - f[left]
        support = (x <= -.6 * period / duration) | (x >= 1 + .6 * period / duration)
        quad = np.polynomial.polynomial.polyfit(x[support], y[support], 2)
        residual = y - np.polynomial.polynomial.polyval(x, quad)
        in_dip = (t[lo:hi] >= start) & (t[lo:hi] <= end)
        row["dip_depth_hz"] = -float(np.min(residual[in_dip]))
        row["dip_area_hz_s"] = -float(np.trapezoid(residual[in_dip], t[lo:hi][in_dip]))
        row["baseline_rmse_hz"] = float(np.sqrt(np.mean(residual[support] ** 2)))
        waveforms.append((row, np.interp(PHASE, x, residual)))

    print(f"{run}: {len(source)} samples, {len(detected)} detections, "
          f"{len(rows)} assigned directions, {len(waveforms)} baseline-supported waveforms", flush=True)
    return rows, waveforms


def summarize(events):
    subsets = [(run, events[events["run"] == run]) for run in INPUTS] + [("Pooled", events)]
    summary = []
    for run, subset in subsets:
        for direction in DIRECTIONS:
            for name in METRICS:
                values = subset.loc[subset["direction"] == direction, name].dropna()
                summary.append(dict(run=run, direction=direction, metric=name, n=len(values),
                                    mean=values.mean(), sd=values.std(), median=values.median(),
                                    q1=values.quantile(.25), q3=values.quantile(.75),
                                    minimum=values.min(), maximum=values.max()))
    return pd.DataFrame(summary)


def save(fig, stem):
    fig.savefig(OUTPUT / f"{stem}.svg")
    fig.savefig(OUTPUT / f"{stem}.png", dpi=450)
    plt.close(fig)


def plot_overlays(waveforms):
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.1), sharex=True, sharey=True,
                             layout="constrained")
    for ax, direction in zip(axes, DIRECTIONS):
        for row, wave in waveforms:
            if row["direction"] == direction:
                t_ms = 1000 * (PHASE - .5) * row["transit_time_s"]
                ax.plot(t_ms, wave, color=COLORS[direction], alpha=.18, lw=.60)
        ax.set(title=direction, xlabel="Time from transit midpoint (ms)")
        ax.axhline(0, color=".60", lw=.65, zorder=0)
    axes[0].set_ylabel("Frequency shift (Hz)")
    save(fig, "01_directional_overlays")


def plot_means(waveforms):
    fig, axes = plt.subplots(1, 3, figsize=(9.1, 3.0), sharex=True, sharey=True,
                             layout="constrained")
    columns = {"normalized_transit_time_pct": 100 * PHASE}
    for ax, direction in zip(axes, DIRECTIONS):
        all_waves = np.array([wave for row, wave in waveforms if row["direction"] == direction])
        mean, sd = all_waves.mean(axis=0), all_waves.std(axis=0, ddof=1)
        color = COLORS[direction]
        ax.plot(100 * PHASE, mean, color=color, label="Pooled mean")
        ax.fill_between(100 * PHASE, mean - sd, mean + sd, color=color, alpha=.16,
                        lw=0, label="±1 SD")
        ax.set_title(direction)
        ax.legend(loc="lower center")
        axes[-1].plot(100 * PHASE, mean, color=color, label=direction)
        key = direction.replace(" ", "_")
        columns[f"{key}_pooled_mean_hz"] = mean
        columns[f"{key}_pooled_sd_hz"] = sd
        for run, stem in [("Run 1", "run1"), ("Run 2", "run2")]:
            group = np.array([wave for row, wave in waveforms
                              if row["direction"] == direction and row["run"] == run])
            columns[f"{key}_{stem}_mean_hz"] = group.mean(axis=0)
    axes[-1].set_title("Directional comparison")
    axes[-1].legend(loc="lower center")
    for ax in axes:
        ax.set_xlabel("Normalized transit time (%)")
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.axhline(0, color=".60", lw=.65, zorder=0)
    axes[0].set_ylabel("Frequency shift (Hz)")
    save(fig, "02_directional_mean_waveforms")
    pd.DataFrame(columns).to_csv(OUTPUT / "mean_waveforms.csv", index=False, float_format="%.8g")


def plot_histograms(events):
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2), layout="constrained",
                             sharex="row", sharey="row")
    for row, metric, scale, step, label in [
        (0, "transit_time_s", 1000., 40., "Transit time (ms)"),
        (1, "dip_depth_hz", 1., .025, "Dip depth (Hz)"),
    ]:
        vals = scale * events[metric].dropna()
        bins = step * np.arange(np.floor(vals.min()/step), np.ceil(vals.max()/step) + 1)
        for col, direction in enumerate(DIRECTIONS):
            ax = axes[row, col]
            groups = [scale * events.loc[(events["direction"] == direction) & (events["run"] == run),
                                         metric].dropna() for run in INPUTS]
            assert sum(np.histogram(values, bins)[0].sum() for values in groups) == sum(map(len, groups))
            ax.hist(groups, bins=bins, stacked=True, label=list(INPUTS), color=list(RUN_COLORS.values()),
                    edgecolor="white", linewidth=.45)
            ax.set(xlabel=label, title=direction if row == 0 else None)
            ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
            if col == 0:
                ax.set_ylabel("Transit count")
            if row == 0 and col == 0:
                ax.legend(loc="upper right")
    for ax in axes.flat:
        ax.tick_params(labelbottom=True)
    save(fig, "03_directional_histograms")


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "semibold", "legend.frameon": False,
                         "svg.fonttype": "none", "axes.linewidth": .75})
    rows, waveforms = [], []
    for run, name in INPUTS.items():
        run_rows, run_waves = read_run(run, name)
        rows.extend(run_rows)
        waveforms.extend(run_waves)
    events = pd.DataFrame(rows)
    assert len(waveforms) == events["dip_depth_hz"].notna().sum()
    events.to_csv(OUTPUT / "transit_events.csv", index=False, float_format="%.9g")
    stats = summarize(events)
    stats.to_csv(OUTPUT / "directional_statistics.csv", index=False, float_format="%.8g")
    print(stats[stats.metric.isin(["transit_time_s", "dip_depth_hz"])].to_string(index=False), flush=True)
    plot_overlays(waveforms)
    plot_means(waveforms)
    plot_histograms(events)


if __name__ == "__main__":
    main()
