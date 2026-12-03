"""Render distributions of the first and last mode-7 antinode dips."""
import argparse
from functools import partial
from pathlib import Path
import sys
import numpy as np
import pandas as pd

OUTPUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUTPUT.parent / "ps400um_pingpong_distributions"))

from analyze_distributions import (
    BIN_HZ, COLORS, GROUPS, ROOT, analyze_run, measure_event, pair_transits, read_metadata,
    plt, MaxNLocator,
)

METRICS = {"a_side_hz": "A-side antinode", "b_side_hz": "B-side antinode",
           "two_end_mean_hz": "Two-end mean"}


def end_measurements(events):
    forward = events.direction == GROUPS[0]
    first, last = events.first_antinode_hz, events.last_antinode_hz
    events["a_side_hz"] = np.where(forward, first, last)
    events["b_side_hz"] = np.where(forward, last, first)
    events["two_end_mean_hz"] = (first + last) / 2
    pairs = pair_transits(events).drop(columns=["ab_dip_depth_hz", "ba_dip_depth_hz", "paired_mean_hz"])
    indexed = events.set_index(["run", "event_id"])
    for metric in METRICS:
        ab = indexed.loc[list(zip(pairs.run, pairs.ab_event_id)), metric].to_numpy()
        ba = indexed.loc[list(zip(pairs.run, pairs.ba_event_id)), metric].to_numpy()
        pairs[f"ab_{metric}"], pairs[f"ba_{metric}"] = ab, ba
        pairs[metric] = (ab + ba) / 2
    return pairs


def save(fig, stem):
    fig.savefig(OUTPUT / f"{stem}.svg")
    fig.savefig(OUTPUT / f"{stem}.png", dpi=450)
    plt.close(fig)


def render(label, groups, bins):
    stem = label.lower().replace(" ", "_")
    fig, axes = plt.subplots(1, 3, figsize=(8.7, 2.9), layout="constrained", sharey=True)
    for ax, (metric, values) in zip(axes, groups.items()):
        box = ax.boxplot(values, tick_labels=GROUPS, whis=1.5, patch_artist=True, widths=.49,
                         medianprops={"color": "#172B37", "linewidth": 1.35},
                         flierprops={"markersize": 2.4, "markerfacecolor": "none", "alpha": .65})
        for patch, color in zip(box["boxes"], COLORS):
            patch.set(facecolor=color, alpha=.32, edgecolor="#172B37", linewidth=1.)
        ax.set(title=METRICS[metric], ylim=(bins[0] - .01, bins[-1] + .01))
    axes[0].set_ylabel("Dip depth (Hz)")
    axes[0].yaxis.set_major_locator(MaxNLocator(6))
    fig.suptitle(f"{label} end-antinode dip depth")
    save(fig, f"{stem}_boxplot")

    fig, axes = plt.subplots(3, 3, figsize=(8.6, 6.2), layout="constrained", sharex=True, sharey=True)
    largest_bin = max(np.histogram(values, bins)[0].max()
                      for values_by_metric in groups.values() for values in values_by_metric)
    for i, (metric, values) in enumerate(groups.items()):
        for j, (ax, group, color) in enumerate(zip(axes[i], values, COLORS)):
            ax.hist(group, bins=bins, color=color, edgecolor="white", linewidth=.35)
            ax.set(title=f"{GROUPS[j]} · {METRICS[metric]}", xlim=(bins[0], bins[-1]),
                   ylim=(0, largest_bin * 1.1))
            if j == 0:
                ax.set_ylabel("Count")
            if i == 2:
                ax.set_xlabel("Dip depth (Hz)")
    axes[0, 0].xaxis.set_major_locator(MaxNLocator(4))
    axes[0, 0].yaxis.set_major_locator(MaxNLocator(5, integer=True))
    fig.suptitle(f"{label} end-antinode dip depth")
    save(fig, f"{stem}_histogram")


def main(reuse_existing=False):
    paths = [(path, read_metadata(path)) for path in (ROOT / "PS400um_pingpong").glob("*.csv")]
    paths.sort(key=lambda item: item[1]["Measurement_start_timestamp_local"])
    transits_path = OUTPUT / "end_antinode_transits.csv"
    pairs_path = OUTPUT / "end_antinode_pairs.csv"
    runs_path = OUTPUT / "runs.csv"
    run_info, transit_tables, pair_tables = [], [], []
    cached = {}
    if reuse_existing:
        cached = {row["session_id"]: row for row in pd.read_csv(runs_path).to_dict("records")}
        existing_events = pd.read_csv(transits_path)
        existing_pairs = pd.read_csv(pairs_path)

    for i, (path, metadata) in enumerate(paths, 1):
        label = f"Run {i}"
        info = cached.get(metadata["SessionID"])
        if info and info["run"] == label and info["file"] == path.name:
            events = existing_events[existing_events.run == label]
            assert len(events) == info["detected"]
            transit_tables.append(events)
            pair_tables.append(existing_pairs[existing_pairs.run == label])
        else:
            events, info = analyze_run(label, path, metadata,
                                       measure=partial(measure_event, end_antinodes=True))
            usable_depth = events[["first_antinode_hz", "last_antinode_hz"]].gt(0).all(axis=1)
            events.loc[events.status.eq("included") & ~usable_depth, "status"] = "invalid end-antinode depth"
            pair_tables.append(end_measurements(events))
            transit_tables.append(events.drop(columns=["dip_depth_hz", "peak_prominence_hz"]))
        run_info.append(info)

    all_events = pd.concat(transit_tables, ignore_index=True)
    pairs = pd.concat(pair_tables, ignore_index=True)
    events = all_events[all_events.status == "included"]
    all_events.to_csv(transits_path, index=False, float_format="%.10g")
    pairs.to_csv(pairs_path, index=False, float_format="%.10g")
    pd.DataFrame(run_info).to_csv(runs_path, index=False)
    all_depths = events[list(METRICS)].to_numpy()
    bins = BIN_HZ * np.arange(np.floor(all_depths.min() / BIN_HZ), np.ceil(all_depths.max() / BIN_HZ) + 1)
    assert np.allclose(np.diff(bins), BIN_HZ)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titleweight": "semibold",
                         "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none"})
    stats, counts = [], []
    for label in [info["run"] for info in run_info] + ["Pooled"]:
        single = events if label == "Pooled" else events[events.run == label]
        paired = pairs if label == "Pooled" else pairs[pairs.run == label]
        groups = {}
        for metric in METRICS:
            groups[metric] = [single.loc[single.direction == direction, metric] for direction in GROUPS[:2]]
            groups[metric].append(paired[metric])
            for name, values in zip(GROUPS, groups[metric]):
                heights, _ = np.histogram(values, bins)
                assert heights.sum() == len(values)
                counts.extend(dict(run=label, metric=metric, group=name, left_hz=lo, right_hz=hi, count=n)
                              for lo, hi, n in zip(bins[:-1], bins[1:], heights))
                stats.append(dict(run=label, metric=metric, group=name, n=len(values),
                                  mean_hz=values.mean(), sd_hz=values.std(), median_hz=values.median(),
                                  q1_hz=values.quantile(.25), q3_hz=values.quantile(.75),
                                  min_hz=values.min(), max_hz=values.max()))
        render(label, groups, bins)
    results = pd.DataFrame(stats)
    results.to_csv(OUTPUT / "end_antinode_statistics.csv", index=False, float_format="%.9g")
    pd.DataFrame(counts).to_csv(OUTPUT / "histogram_counts.csv", index=False, float_format="%.4g")
    print(results[results.run == "Pooled"].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse-existing", action="store_true",
                        help="Reuse analyzed sessions when their source files have not changed.")
    main(reuse_existing=parser.parse_args().reuse_existing)
