"""Build within-run and pooled PS400 dip-depth distributions."""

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
from pingpong_review import (
    BIN_HZ, COLORS, GROUPS, analyze_run, measure_event, pair_transits, read_metadata,
)


def save(fig, stem):
    for ext in ("svg", "png"):
        fig.savefig(OUTPUT / f"{stem}.{ext}", dpi=450)
    plt.close(fig)


def boxplot(title, groups, bounds, stem):
    fig, ax = plt.subplots(figsize=(4.55, 3.25), layout="constrained")
    box = ax.boxplot(groups, tick_labels=GROUPS, whis=1.5, patch_artist=True, widths=.47,
                     medianprops={"color": "#172B37", "linewidth": 1.35},
                     flierprops={"markersize": 2.7, "markerfacecolor": "none", "alpha": .62})
    for patch, color in zip(box["boxes"], COLORS):
        patch.set(facecolor=color, alpha=.32, edgecolor="#172B37", linewidth=1.1)
    ax.set(title=title, ylabel="Dip depth (Hz)", ylim=bounds)
    ax.yaxis.set_major_locator(MaxNLocator(6))
    save(fig, f"{stem}_boxplot")


def histogram(title, groups, bins, max_count, stem):
    fig, axes = plt.subplots(1, 3, figsize=(7.9, 2.65), layout="constrained", sharex=True, sharey=True)
    for ax, name, group, color in zip(axes, GROUPS, groups, COLORS):
        ax.hist(group, bins=bins, color=color, edgecolor="white", linewidth=.35)
        ax.set(title=name, xlabel="Dip depth (Hz)", xlim=(bins[0], bins[-1]), ylim=(0, max_count))
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_locator(MaxNLocator(5, integer=True))
    axes[0].set_ylabel("Count")
    fig.suptitle(title, fontsize=11, fontweight="semibold")
    save(fig, f"{stem}_histogram")


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "semibold",
                         "svg.fonttype": "none", "axes.linewidth": .75})
    paths = [(path, read_metadata(path)) for path in (ROOT / "PS400um_pingpong").glob("*.csv")]
    paths.sort(key=lambda item: item[1]["Measurement_start_timestamp_local"])
    runs = []
    entries = []
    for index, (path, metadata) in enumerate(paths, 1):
        result, info = analyze_run(f"Run {index}", path, metadata)
        entries.append(info)
        runs.append(result)
    events = pd.concat(runs, ignore_index=True)
    pairs = pair_transits(events)
    events.to_csv(OUTPUT / "transits.csv", index=False, float_format="%.10g")
    pairs.to_csv(OUTPUT / "bidirectional_pairs.csv", index=False, float_format="%.10g")
    pd.DataFrame(entries).to_csv(OUTPUT / "runs.csv", index=False)

    valid = events[events.status == "included"]
    values = np.r_[valid.dip_depth_hz, pairs.paired_mean_hz]
    bins = np.arange(np.floor(values.min() / BIN_HZ), np.ceil(values.max() / BIN_HZ) + 1) * BIN_HZ
    bounds = (bins[0] - .01, bins[-1] + .01)
    assert np.allclose(np.diff(bins), BIN_HZ)
    counts, stats = [], []
    for label in [info["run"] for info in entries] + ["Pooled"]:
        by_run = valid if label == "Pooled" else valid[valid.run == label]
        pair_group = pairs if label == "Pooled" else pairs[pairs.run == label]
        groups = [by_run.loc[by_run.direction == direction, "dip_depth_hz"] for direction in GROUPS[:2]]
        groups.append(pair_group.paired_mean_hz)
        peaks = []
        for name, group in zip(GROUPS, groups):
            heights, _ = np.histogram(group, bins)
            assert heights.sum() == len(group)
            peaks.append(heights.max())
            counts.extend(dict(run=label, group=name, left_hz=left, right_hz=right, count=count)
                          for left, right, count in zip(bins[:-1], bins[1:], heights))
            stats.append(dict(run=label, group=name, n=len(group), mean_hz=group.mean(),
                              sd_hz=group.std(), median_hz=group.median(), q1_hz=group.quantile(.25),
                              q3_hz=group.quantile(.75), min_hz=group.min(), max_hz=group.max()))
        stem = label.lower().replace(" ", "_")
        title = f"{label} dip depth" if label != "Pooled" else "Pooled dip depth"
        boxplot(title, groups, bounds, stem)
        histogram(title, groups, bins, max(peaks) * 1.10, stem)
    pd.DataFrame(stats).to_csv(OUTPUT / "dip_depth_statistics.csv", index=False, float_format="%.9g")
    pd.DataFrame(counts).to_csv(OUTPUT / "histogram_counts.csv", index=False, float_format="%.4g")
    print(pd.DataFrame(stats).to_string(index=False))
    print(events.groupby(["run", "status"]).size().to_string())


if __name__ == "__main__":
    main()
