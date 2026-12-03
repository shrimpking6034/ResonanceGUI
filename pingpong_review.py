"""Offline analysis of complete ping-pong particle transits."""

import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from live_particle_peaks import calibrate_peak_detector, detect_peak_trains
from live_savgol import filter_frequency_ms
from particle_detection import AnalysisCancelled
from particle_review_core import Settings

FIELDS = ["Time_s", "Frequency_Hz", "PressureCommand_A_V", "PressureCommand_B_V"]
GROUPS = ("A to B", "B to A", "Paired mean")
COLORS = ("#0072B2", "#B84A00", "#257D6B")
HALO = 65000  # >20 s at the recorded frequency-stream rate
BIN_HZ = .01
END_METRICS = {
    "a_side_hz": "A-side antinode",
    "b_side_hz": "B-side antinode",
    "two_end_mean_hz": "Two-end mean",
}
METRICS = {**END_METRICS, "dip_depth_hz": "Whole-transit dip"}
PAIR_COLUMNS = [
    "run", "first_event_id", "second_event_id", "ab_event_id", "ba_event_id",
    "ab_start_s", "ba_start_s", "ab_dip_depth_hz", "ba_dip_depth_hz", "paired_mean_hz",
]


def read_metadata(path):
    keys = ("SessionID", "Measurement_start_timestamp_local")
    wanted = tuple(f"# Metadata,{key}," for key in keys)
    metadata = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for line in handle:
            if not line.startswith("# Metadata,"):
                break
            # The detector can write very long history fields. This review
            # only needs the identifiers for labeling and ordering recordings.
            if line.startswith(wanted):
                _, key, *value = next(csv.reader([line]))
                metadata[key] = ",".join(value)
                if len(metadata) == len(keys):
                    break
    return metadata


def blocks(path):
    last_pair = None
    leg = 0
    for data in pd.read_csv(path, usecols=FIELDS, dtype=float, comment="#", chunksize=800000):
        block = data[FIELDS].to_numpy().T
        commands = block[2:]
        changed = np.r_[last_pair is not None and np.any(commands[:, 0] != last_pair),
                        np.any(commands[:, 1:] != commands[:, :-1], axis=0)]
        legs = leg + np.cumsum(changed)
        leg, last_pair = int(legs[-1]), commands[:, -1].copy()
        yield block, legs


def measure_event(t, f, a, b, legs, event, *, end_antinodes=False):
    # Match the original Run 1–6 metric after the live detector added integration padding.
    start = event.get("first_peak_time_s", event["event_start_s"])
    end = event.get("last_peak_time_s", event["event_end_s"])
    left, right = np.searchsorted(t, [start, end])
    direction = np.sign(a[left] - b[left])
    stable = np.isfinite(direction) and direction != 0 and legs[left] == legs[right]
    row = dict(command_leg=int(legs[left]), direction=GROUPS[int(direction < 0)] if stable else "",
               start_s=start, end_s=end, transit_time_s=end - start, ao0_v=a[left], ao1_v=b[left],
               dip_depth_hz=np.nan, peak_prominence_hz=event["depth_hz"],
               baseline_rmse_hz=np.nan, status="ambiguous command")
    if not stable:
        return row
    period = event["peak_spacing_s"]
    width = max(1.25 * period, .16 * (end - start))
    lo, hi = np.searchsorted(t, [start - width, end + width])
    if lo == 0 or hi >= len(t) or legs[lo] != legs[hi] or np.any(np.diff(t[lo:hi]) > .5 * period):
        row["status"] = "incomplete baseline support"
        return row
    x = (t[lo:hi] - start) / (end - start)
    y = f[lo:hi] - f[left]
    flank = (t[lo:hi] <= start - .60 * period) | (t[lo:hi] >= end + .60 * period)
    fit = np.polynomial.polynomial.polyfit(x[flank], y[flank], 2)
    residual = y - np.polynomial.polynomial.polyval(x, fit)
    depth = -float(residual[(x >= 0) & (x <= 1)].min())
    row.update(dip_depth_hz=depth, baseline_rmse_hz=np.sqrt(np.mean(residual[flank] ** 2)),
               status="included")
    if end_antinodes:
        for name, center in (("first", start), ("last", end)):
            indices = np.flatnonzero(np.abs(t[lo:hi] - center) <= .25 * period)
            deepest = indices[residual[indices].argmin()]
            row[f"{name}_antinode_time_s"] = float(t[lo + deepest])
            row[f"{name}_antinode_hz"] = -float(residual[deepest])
    return row


def _check_cancelled(cancelled):
    if cancelled and cancelled():
        raise AnalysisCancelled()


def analyze_run(run, path, metadata, *, measure=measure_event, progress=None, cancelled=None):
    _check_cancelled(cancelled)
    reader = iter(blocks(path))
    first = next(reader, None)
    if first is None or first[0].shape[1] < 30:
        raise ValueError("A recording must contain at least 30 samples and an initial 8-second blank.")
    current, current_legs = first
    origin_s = float(current[0, 0])
    prior, prior_legs = current[:, :0], current_legs[:0]
    thresholds = None
    rows, samples = [], 0
    while True:
        _check_cancelled(cancelled)
        following, following_legs = next(reader, (current[:, :0], current_legs[:0]))
        t, raw, a, b = np.concatenate((prior, current, following[:, :HALO]), axis=1)
        legs = np.concatenate((prior_legs, current_legs, following_legs[:HALO]))
        f, window = filter_frequency_ms(t, raw, enabled=True, window_ms=10., polyorder=4)
        guard = (window // 2) * np.median(np.diff(t))
        if thresholds is None:
            if t[-1] < origin_s + 8.:
                raise ValueError("A recording must include an initial 8-second blank.")
            blank = t < origin_s + 8.
            thresholds = calibrate_peak_detector(t[blank], f[blank],
                                                 Settings(reference_start=origin_s + .6,
                                                          reference_end=origin_s + 7.4), guard)
        stop_s = following[0, 0] if following.shape[1] else np.inf
        # Include context on both sides, then keep only centers owned by this chunk.
        hits = detect_peak_trains(t, f, Settings(), thresholds, 7, after_s=origin_s + 8., edge_guard_s=guard)
        rows.extend(measure(t, f, a, b, legs, hit) for hit in hits
                    if current[0, 0] <= hit["time_s"] < stop_s)
        samples += current.shape[1]
        if progress:
            progress(samples)
        if not following.shape[1]:
            break
        if samples % 4000000 == 0:
            print(f"{run}: {samples:,} samples processed", flush=True)
        prior, prior_legs = current[:, -HALO:], current_legs[-HALO:]
        current, current_legs = following, following_legs
    _check_cancelled(cancelled)
    result = pd.DataFrame(rows, columns=None if rows else ["status", "command_leg", "direction"])
    result.insert(0, "event_id", np.arange(1, len(rows) + 1))
    result.insert(0, "run", run)
    info = dict(run=run, file=path.name, source_path=str(path.resolve()), session_id=metadata.get("SessionID", ""),
                started_local=metadata.get("Measurement_start_timestamp_local", ""), samples=samples,
                end_s=current[0, -1], duration_s=current[0, -1] - origin_s, detected=len(rows))
    return result, info


def pair_transits(events):
    results = []
    for run, by_run in events.groupby("run", sort=False):
        unique_legs = by_run[~by_run.duplicated("command_leg", keep=False)]
        valid = unique_legs[unique_legs.status == "included"].sort_values("command_leg")
        candidates = iter(valid.itertuples(index=False))
        previous = None
        for event in candidates:
            if (previous is not None and event.command_leg == previous.command_leg + 1
                    and event.direction != previous.direction):
                ab, ba = (previous, event) if previous.direction == GROUPS[0] else (event, previous)
                results.append(dict(run=run, first_event_id=previous.event_id, second_event_id=event.event_id,
                                    ab_event_id=ab.event_id, ba_event_id=ba.event_id,
                                    ab_start_s=ab.start_s, ba_start_s=ba.start_s,
                                    ab_dip_depth_hz=ab.dip_depth_hz, ba_dip_depth_hz=ba.dip_depth_hz,
                                    paired_mean_hz=(ab.dip_depth_hz + ba.dip_depth_hz) / 2))
                previous = None
            else:
                previous = event
    return pd.DataFrame(results, columns=PAIR_COLUMNS)


@dataclass
class ReviewResult:
    runs: pd.DataFrame
    transits: pd.DataFrame
    pairs: pd.DataFrame
    statistics: pd.DataFrame
    bins: np.ndarray

    @property
    def scopes(self):
        return [*self.runs.run, "Pooled"]

    def groups(self, scope, metric):
        events = self.transits[self.transits.status == "included"]
        pairs = self.pairs
        if scope != "Pooled":
            events, pairs = events[events.run == scope], pairs[pairs.run == scope]
        return [
            *(events.loc[events.direction == direction, metric].dropna().to_numpy()
              for direction in GROUPS[:2]),
            pairs[metric].dropna().to_numpy(),
        ]


def _end_depths(events):
    first, last = events.first_antinode_hz, events.last_antinode_hz
    forward = events.direction == GROUPS[0]
    events["a_side_hz"] = np.where(forward, first, last)
    events["b_side_hz"] = np.where(forward, last, first)
    events["two_end_mean_hz"] = (first + last) / 2
    pairs = pair_transits(events).rename(columns={"paired_mean_hz": "dip_depth_hz"})
    indexed = events.set_index(["run", "event_id"])
    for metric in END_METRICS:
        ab = indexed.loc[list(zip(pairs.run, pairs.ab_event_id)), metric].to_numpy()
        ba = indexed.loc[list(zip(pairs.run, pairs.ba_event_id)), metric].to_numpy()
        pairs[f"ab_{metric}"], pairs[f"ba_{metric}"] = ab, ba
        pairs[metric] = (ab + ba) / 2
    return pairs


def analyze_recordings(paths, progress=None, cancelled=None):
    sources = [(path, read_metadata(path)) for path in dict.fromkeys(map(Path, paths))]
    if not sources:
        raise ValueError("Select at least one raw CSV file.")
    sources.sort(key=lambda item: (item[1].get("Measurement_start_timestamp_local", ""), item[0].name))
    entries, chunks = [], []
    for i, (path, metadata) in enumerate(sources):
        def report(samples):
            if progress:
                progress(i, len(sources), f"{path.name}   {samples:,} samples")

        report(0)
        try:
            table, info = analyze_run(f"Run {i + 1}", path, metadata,
                                      measure=_measure_end_event, progress=report, cancelled=cancelled)
        except (ValueError, OSError) as exc:
            raise ValueError(f"{path.name}: {exc}") from exc
        entries.append(info)
        chunks.append(table)
    _check_cancelled(cancelled)
    events = pd.concat(chunks, ignore_index=True)
    for column in ["first_antinode_hz", "last_antinode_hz", "dip_depth_hz"]:
        if column not in events:
            events[column] = np.nan
    invalid = ~events[["first_antinode_hz", "last_antinode_hz"]].gt(0).all(axis=1)
    events.loc[events.status.eq("included") & invalid, "status"] = "invalid end-antinode depth"
    if not events.status.eq("included").any():
        raise ValueError("No mode-7 transits with a stable pressure direction and usable baseline were found.")
    pairs = _end_depths(events)
    values = events.loc[events.status.eq("included"), list(METRICS)].to_numpy()
    start_bin = int(np.floor(values.min() / BIN_HZ))
    stop_bin = max(start_bin + 1, int(np.ceil(values.max() / BIN_HZ)))
    bins = np.arange(start_bin, stop_bin + 1) * BIN_HZ
    result = ReviewResult(pd.DataFrame(entries), events, pairs, pd.DataFrame(), bins)
    stats = []
    for scope in result.scopes:
        for metric in METRICS:
            for group, samples in zip(GROUPS, result.groups(scope, metric)):
                v = pd.Series(samples, dtype=float)
                stats.append(dict(run=scope, metric=metric, group=group, n=len(v),
                                  mean_hz=v.mean(), sd_hz=v.std(), median_hz=v.median(),
                                  q1_hz=v.quantile(.25), q3_hz=v.quantile(.75),
                                  min_hz=v.min(), max_hz=v.max()))
    result.statistics = pd.DataFrame(stats)
    return result


def _measure_end_event(t, f, a, b, legs, event):
    return measure_event(t, f, a, b, legs, event, end_antinodes=True)


def draw_figure(figure, result, scope, kind, metric_set):
    """Render with local styling for identical Qt previews and exports."""
    metrics = END_METRICS if metric_set == "ends" else {"dip_depth_hz": METRICS["dip_depth_hz"]}
    title = f"{scope} {'end-antinode' if metric_set == 'ends' else 'whole-transit'} dip depth"
    groups = {metric: result.groups(scope, metric) for metric in metrics}
    bins = result.bins
    style = {"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False,
             "axes.spines.right": False, "axes.titleweight": "semibold"}
    figure.clear()
    figure.set_layout_engine("constrained")
    with rc_context(style):
        if kind == "boxplot":
            axes = figure.subplots(1, len(metrics), sharey=True, squeeze=False)[0]
            for axis, (metric, samples) in zip(axes, groups.items()):
                box = axis.boxplot(samples, tick_labels=GROUPS, patch_artist=True, widths=.49,
                                   medianprops={"color": "#172B37"},
                                   flierprops={"markersize": 2.4, "markerfacecolor": "none"})
                for patch, color in zip(box["boxes"], COLORS):
                    patch.set(facecolor=color, alpha=.32, edgecolor="#172B37")
                if len(metrics) > 1:
                    axis.set_title(metrics[metric])
                axis.set_ylim(bins[0] - BIN_HZ, bins[-1] + BIN_HZ)
            axes[0].set_ylabel("Dip depth (Hz)")
            axes[0].yaxis.set_major_locator(MaxNLocator(6))
        else:
            axes = figure.subplots(len(metrics), len(GROUPS), sharex=True, sharey=True, squeeze=False)
            max_count = max(np.histogram(values, bins)[0].max()
                            for samples in groups.values() for values in samples)
            for i, (metric, samples) in enumerate(groups.items()):
                for j, (axis, values, color) in enumerate(zip(axes[i], samples, COLORS)):
                    axis.hist(values, bins=bins, color=color, edgecolor="white", linewidth=.35)
                    panel = f"{GROUPS[j]} · {metrics[metric]}" if len(metrics) > 1 else GROUPS[j]
                    axis.set(title=panel, xlim=(bins[0], bins[-1]), ylim=(0, max(1, max_count * 1.1)))
                    if j == 0:
                        axis.set_ylabel("Count")
                    if i == len(metrics) - 1:
                        axis.set_xlabel("Dip depth (Hz)")
            axes[0, 0].xaxis.set_major_locator(MaxNLocator(4))
            axes[0, 0].yaxis.set_major_locator(MaxNLocator(5, integer=True))
        figure.suptitle(title, fontweight="semibold")


def export_review(result, destination, metric_set, formats, progress=None, cancelled=None, *, scopes=None):
    scopes = result.scopes if scopes is None else list(dict.fromkeys(scopes))
    if not scopes or not set(scopes).issubset(result.scopes):
        raise ValueError("저장할 Run 또는 전체 통합을 선택하세요.")
    included_runs = result.runs.run if "Pooled" in scopes else scopes
    destination = Path(destination)
    target = destination / datetime.now().strftime("PingPong_%Y%m%d_%H%M%S_%f")
    with TemporaryDirectory(dir=destination) as temp:
        stage = Path(temp) / "review"
        stage.mkdir()
        total = len(scopes) * 2
        done = 0
        for scope in scopes:
            for kind in ("boxplot", "histogram"):
                _check_cancelled(cancelled)
                if progress:
                    progress(done, total, f"{scope} · {kind}")
                height = 3.25 if kind == "boxplot" else (6.2 if metric_set == "ends" else 2.65)
                width = 4.55 if kind == "boxplot" and metric_set != "ends" else 8.7
                figure = Figure(figsize=(width, height))
                FigureCanvasAgg(figure)
                draw_figure(figure, result, scope, kind, metric_set)
                stem = scope.lower().replace(" ", "_") + f"_{metric_set}_{kind}"
                for ext in formats:
                    _check_cancelled(cancelled)
                    with rc_context({"svg.fonttype": "none"}):
                        figure.savefig(stage / f"{stem}.{ext}", dpi=450, facecolor="white")
                figure.clear()
                done += 1
        for name in ("runs", "transits", "pairs", "statistics"):
            table = getattr(result, name)
            selected = scopes if name == "statistics" else included_runs
            table[table.run.isin(selected)].to_csv(stage / f"{name}.csv", index=False, float_format="%.10g")
        _check_cancelled(cancelled)
        stage.rename(target)
    return target


