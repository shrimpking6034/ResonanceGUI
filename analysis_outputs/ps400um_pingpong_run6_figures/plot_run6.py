"""Draw Run 6 overview and representative mode-7 transit figures."""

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

SUMMARY = OUTPUT.parent / "ps400um_pingpong_end_antinode"
COLORS = {"A to B": "#0072A8", "B to A": "#BC4E1D"}
BIN_S = .5
CONTEXT_S = 6.


def representative_transits():
    events = pd.read_csv(SUMMARY / "end_antinode_transits.csv")
    run6 = events[(events.run == "Run 6") & (events.status == "included")]
    features = ["transit_time_s", "a_side_hz", "b_side_hz"]
    results = {}
    for direction, group in run6.groupby("direction", sort=True):
        values = group[features]
        iqr = values.quantile(.75) - values.quantile(.25)
        score = ((values - values.median()).div(iqr).pow(2)).sum(axis=1)
        results[direction] = group.loc[score.idxmin()]
    return results


def scan(path, selected):
    """Save the first, last and both extrema in each bin, using raw-sample times."""
    traces = {direction: [] for direction in selected}
    blank, reduced = [], []
    counts = 0
    tail = np.empty((0, 2))
    reader = pd.read_csv(path, usecols=["Time_s", "Frequency_Hz"], dtype=float,
                         comment="#", chunksize=900000)
    for frame in reader:
        samples = frame[["Time_s", "Frequency_Hz"]].to_numpy()
        t, _ = samples.T
        assert np.isfinite(samples).all()
        if t[0] < 8.:
            blank.append(samples[t < 8.])
        for direction, row in selected.items():
            lo, hi = t.searchsorted([row.start_s - CONTEXT_S, row.end_s + CONTEXT_S])
            if hi > lo:
                traces[direction].append(samples[lo:hi])
        block = np.vstack([tail, samples])
        edges = np.flatnonzero(np.r_[True, np.diff(np.floor(block[:, 0] / BIN_S)) > 0])
        # Carry the unfinished bin into the next parser chunk.
        for left, right in zip(edges[:-1], edges[1:]):
            y = block[left:right, 1]
            take = np.unique([0, y.argmin(), y.argmax(), len(y) - 1])
            reduced.append(block[left + take])
        tail = block[edges[-1]:]
        counts += len(samples)
    y = tail[:, 1]
    reduced.append(tail[np.unique([0, y.argmin(), y.argmax(), len(y) - 1])])
    return np.concatenate(reduced), np.concatenate(blank), {
        name: np.concatenate(parts) for name, parts in traces.items()
    }, counts


def corrected_transit(raw, row, thresholds):
    t, y = raw.T
    f, window = filter_frequency_ms(t, y, enabled=True, window_ms=10., polyorder=4)
    guard = (window // 2) * np.median(np.diff(t))
    hits = detect_peak_trains(t, f, Settings(), thresholds, 7, after_s=8., edge_guard_s=guard)
    hit = min(hits, key=lambda event: abs(event["event_start_s"] - row.start_s))
    start, end, period = (hit[key] for key in ("event_start_s", "event_end_s", "peak_spacing_s"))
    assert np.allclose([start, end], [row.start_s, row.end_s], rtol=0, atol=.002)
    outer = max(1.25 * period, .16 * (end - start))
    lo, hi = np.searchsorted(t, [start - outer, end + outer])
    ts = t[lo:hi]
    x = (ts - start) / (end - start)
    signal = f[lo:hi] - f[lo]
    flank = (ts <= start - .6 * period) | (ts >= end + .6 * period)
    baseline = np.polynomial.polynomial.polyfit(x[flank], signal[flank], 2)
    return 1000 * (ts - start), signal - np.polynomial.polynomial.polyval(x, baseline)


def save(fig, name):
    fig.savefig(OUTPUT / f"{name}.svg")
    fig.savefig(OUTPUT / f"{name}.png", dpi=450)
    plt.close(fig)


def main():
    run = pd.read_csv(SUMMARY / "runs.csv").set_index("run").loc["Run 6"]
    selected = representative_transits()
    overview, blank, raw, samples = scan(ROOT / "PS400um_pingpong" / run.file, selected)
    assert samples == run.samples and np.isclose(overview[-1, 0], run.end_s, atol=1e-7, rtol=0)
    t, y = blank.T
    smooth, window = filter_frequency_ms(t, y, enabled=True, window_ms=10., polyorder=4)
    thresholds = calibrate_peak_detector(t, smooth, Settings(reference_start=.6, reference_end=7.4),
                                         (window // 2) * np.median(np.diff(t)))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.titleweight": "semibold", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.linewidth": .75, "svg.fonttype": "none"})
    fig, (full, detail) = plt.subplots(2, 1, figsize=(8.7, 4.55), layout="constrained",
                                       sharex=True, height_ratios=(1, 1.35))
    t, y = overview.T
    for ax, title in ((full, "Full frequency range"), (detail, "Expanded frequency range")):
        ax.plot(t / 60., y, color="#005A87", linewidth=.65)
        ax.set(title=title, xlim=(t[0] / 60., t[-1] / 60.))
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
    low, high = np.quantile(y, [.001, .999])
    detail.set_ylim(10 * np.floor(low / 10), 10 * np.ceil(high / 10))
    detail.set_xlabel("Elapsed time (min)")
    fig.supylabel("PLL frequency (Hz)")
    fig.suptitle("Run 6 frequency trace", fontweight="semibold")
    save(fig, "run_6_full_frequency_trace")

    fig, axes = plt.subplots(1, 2, figsize=(8.7, 3.0), layout="constrained", sharex=True, sharey=True)
    for ax, direction in zip(axes, COLORS):
        row = selected[direction]
        t_ms, shift = corrected_transit(raw[direction], row, thresholds)
        ax.plot(t_ms, shift, color=COLORS[direction], lw=1.45)
        ax.axhline(0, color="#A6AFB3", linewidth=.6, zorder=0)
        ax.set(title=direction, xlabel="Time from first antinode (ms)")
        print(direction, int(row.event_id), row.start_s, row.transit_time_s, flush=True)
    axes[0].set_ylabel("Frequency shift (Hz)")
    axes[0].yaxis.set_major_locator(MaxNLocator(5))
    fig.suptitle("Run 6 representative particle transits", fontweight="semibold")
    save(fig, "run_6_representative_particle_transits")
    print(f"Run 6: {samples:,} raw samples, {len(overview):,} overview points")


if __name__ == "__main__":
    main()
