"""Detect complete multi-peak particle transits in a live PLL frequency trace."""

import numpy as np
from functools import lru_cache
from scipy.signal import fftconvolve, find_peaks

from particle_review_core import robust_sigma


PEAK_PERIODS_S = (.025, .035, .050, .070, .100, .140, .200, .280, .400, .560)
# Covers up to ten peaks and the filter/continuation checks on both sides.
PEAK_LOOKBACK_S = 18.0


def _continuous_segments(time_s, frequency_hz, edge_guard_s):
    """Keep a missing sample or invalid reading from joining two partial trains."""
    dt = np.diff(time_s)
    if not len(dt):
        return
    if not np.all(np.isfinite(dt) & (dt > 0)):
        raise ValueError("Peak detection requires strictly increasing, finite timestamps.")
    # Absolute timestamps at different block offsets can differ by a few ulps.
    # Picosecond rounding keeps integer kernel/prominence windows identical.
    nominal_dt = float(np.round(np.median(dt), 12))
    finite = np.isfinite(frequency_hz)
    cuts = np.flatnonzero((dt > 1.5 * nominal_dt) | (finite[1:] != finite[:-1])) + 1
    bounds = np.r_[0, cuts, len(time_s)]
    for left, right in zip(bounds[:-1], bounds[1:]):
        if right - left < 30 or not finite[left]:
            continue
        t, f = time_s[left:right], frequency_hz[left:right]
        if np.any(np.abs(dt[left:right - 1] - nominal_dt) > .05 * nominal_dt):
            grid = t[0] + nominal_dt * np.arange(int((t[-1] - t[0]) / nominal_dt) + 1)
            f, t = np.interp(grid, t, f), grid
        # A centered SG prefilter can use samples across gaps. Exclude that support.
        if edge_guard_s:
            left = np.searchsorted(t, t[0] + edge_guard_s)
            right = np.searchsorted(t, t[-1] - edge_guard_s, side='right')
            t, f = t[left:right], f[left:right]
        if len(t) >= 30:
            yield t, f, nominal_dt


@lru_cache(maxsize=128)
def _peak_kernel(dt, period_s):
    radius = int(np.ceil(1.6 * period_s / dt))
    x = np.arange(-radius, radius + 1) * (dt / period_s)
    broad = np.exp(-.5 * (x / .38) ** 2)
    fine = np.exp(-.5 * (x / .075) ** 2)
    kernel = broad / broad.sum() - fine / fine.sum()
    kernel.setflags(write=False)
    return kernel, radius


def _peak_trace(frequency_hz, dt, period_s):
    """Remove slow drift and high-frequency noise, with downward dips positive."""
    kernel, radius = _peak_kernel(float(dt), float(period_s))
    return fftconvolve(frequency_hz - frequency_hz[0], kernel, mode='same'), radius


def calibrate_peak_detector(time_s, frequency_hz, settings, edge_guard_s=0.0):
    """Freeze a per-scale prominence threshold from the particle-free startup interval."""
    segments = list(_continuous_segments(time_s, frequency_hz, edge_guard_s))
    thresholds = []
    for period_s in PEAK_PERIODS_S:
        blank = []
        for t, f, dt in segments:
            if period_s < 8 * dt or t[-1] - t[0] < 3.2 * period_s:
                continue
            depth, radius = _peak_trace(f, dt, period_s)
            left = max(radius, np.searchsorted(t, settings.reference_start))
            right = min(len(t) - radius, np.searchsorted(t, settings.reference_end, side='right'))
            if right > left:
                blank.append(depth[left:right])
        if sum(map(len, blank)) < 30:
            continue
        sigma = robust_sigma(np.concatenate(blank))
        thresholds.append(dict(period_s=period_s, sigma_hz=sigma,
                               threshold_hz=max(settings.floor_hz, settings.sigma_multiplier * sigma)))
    if not thresholds:
        raise ValueError("Peak calibration needs more continuous blank samples at the current rate.")
    return thresholds


def _transit_bounds(t, peaks, props, first, stop, dt, spacing_s):
    """Include the outside flanks of the first and last lobes, not just minima.

    Extend the measured half-prominence widths to approximately three Gaussian
    sigma. At least half a peak spacing includes narrow lobe tails; the 0.9
    spacing limit prevents a broad or asymmetric flank from swallowing another
    cycle. Bounds always refer to available samples in this continuous segment.
    """
    first_peak, last_peak = int(peaks[first]), int(peaks[stop - 1])
    factor = 3.0 / np.sqrt(2.0 * np.log(2.0))
    left_width = (first_peak - props['left_ips'][first]) * dt
    right_width = (props['right_ips'][stop - 1] - last_peak) * dt
    left_pad = float(np.clip(factor * left_width, .5 * spacing_s, .9 * spacing_s))
    right_pad = float(np.clip(factor * right_width, .5 * spacing_s, .9 * spacing_s))
    left = max(0, int(np.searchsorted(t, t[first_peak] - left_pad)))
    right = min(len(t) - 1, int(np.searchsorted(t, t[last_peak] + right_pad, side='right')) - 1)
    return float(t[left]), float(t[right])


def _trains(t, f, dt, row, analyze_start, analyze_end, after_s, peak_count):
    period_s, threshold = row['period_s'], row['threshold_hz']
    samples = period_s / dt
    if samples < 8 or t[-1] - t[0] < 8 * period_s:
        return
    depth, _ = _peak_trace(f, dt, period_s)
    peaks, props = find_peaks(depth, prominence=threshold,
                              width=(.16 * samples, .95 * samples),
                              wlen=int(2.5 * samples))
    times, prominence = t[peaks], props['prominences']
    if len(peaks) < peak_count:
        return
    # Successive gaps must describe one transit, with room for speed to vary.
    gaps = np.lib.stride_tricks.sliding_window_view(np.diff(times), peak_count - 1)
    spacing = np.median(gaps, axis=1)
    plausible = ((spacing >= .70 * period_s) & (spacing <= 1.40 * period_s)
                 & (gaps.min(axis=1) >= .67 * spacing) & (gaps.max(axis=1) <= 1.43 * spacing))
    for first in np.flatnonzero(plausible):
        stop = first + peak_count
        train = slice(first, stop)
        start_s, end_s = float(times[first]), float(times[stop - 1])
        typical = float(spacing[first])
        # Allow time for filter and prominence support, plus a possible extra peak.
        context = 3.5 * period_s + 1.45 * typical
        confirmed_at = end_s + context
        if (start_s < max(after_s, t[0] + context)
                or not analyze_start <= confirmed_at <= min(t[-1], analyze_end)):
            continue
        heights = prominence[train]
        contrast = float(np.median(heights))
        if heights.min() < .38 * contrast:
            continue
        before = first > 0 and .62 * typical <= start_s - times[first - 1] <= 1.45 * typical
        after = stop < len(times) and .62 * typical <= times[stop] - end_s <= 1.45 * typical
        if (before and prominence[first - 1] >= .42 * contrast
                or after and prominence[stop] >= .42 * contrast):
            continue
        center = peaks[first + peak_count // 2]
        strongest = peaks[first + np.argmax(heights)]
        full_start_s, full_end_s = _transit_bounds(t, peaks, props, first, stop, dt, typical)
        yield dict(time_s=float(t[center]), peak_time_s=float(t[strongest]),
                   event_start_s=full_start_s, event_end_s=full_end_s,
                   duration_s=full_end_s - full_start_s,
                   first_peak_time_s=start_s, last_peak_time_s=end_s,
                   peak_train_duration_s=end_s - start_s,
                   boundary_method='outer_peak_width',
                   selection_source='auto', family=f'mode{peak_count}', peak_count=peak_count,
                   peak_spacing_s=typical, depth_hz=float(heights.max()), contrast_hz=contrast,
                   width_s=float(np.median(props['widths'][train]) * dt),
                   reference_ratio=contrast / max(row['sigma_hz'], 1e-12),
                   detection_threshold_hz=threshold, quality='ok', confirmed_at_s=confirmed_at)


def peak_trains_overlap(first, second):
    """The same physical transit can pass the criteria at neighboring scales."""
    # Expanded integration windows can touch for distinct nearby transits.
    # Keep duplicate detection based on the actual peak trains.
    return (first.get('first_peak_time_s', first['event_start_s'])
            < second.get('last_peak_time_s', second['event_end_s'])
            and second.get('first_peak_time_s', second['event_start_s'])
            < first.get('last_peak_time_s', first['event_end_s']))


def detect_peak_trains(time_s, frequency_hz, settings, thresholds, peak_count,
                       after_s=0.0, edge_guard_s=0.0):
    """Return one event per complete train, indexed by when it could be confirmed."""
    candidates = []
    for t, f, dt in _continuous_segments(time_s, frequency_hz, edge_guard_s):
        for row in thresholds:
            candidates.extend(_trains(t, f, dt, row, settings.analyze_start,
                                      settings.analyze_end, after_s, peak_count))
    events = []
    # Prefer the earliest confirmation, as the live worker would when replaying in chunks.
    for hit in sorted(candidates, key=lambda event: event['confirmed_at_s']):
        if not any(peak_trains_overlap(hit, event) for event in events):
            events.append(hit)
    return sorted(events, key=lambda event: event['time_s'])
