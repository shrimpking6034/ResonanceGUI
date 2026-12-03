"""Instrument-free particle analysis shared by live and offline workers."""
from dataclasses import dataclass, asdict, replace
from bisect import bisect_left
import numpy as np
import pandas as pd

from live_savgol import filter_frequency_ms
from live_particle_peaks import (PEAK_LOOKBACK_S, calibrate_peak_detector,
                                 detect_peak_trains, peak_trains_overlap)
from particle_review_core import calibrate_detector, detect_calibrated, pressure_changes

ALGORITHM_VERSION = 'shared-particle-2'


class AnalysisCancelled(Exception):
    pass


@dataclass
class DetectionOptions:
    profile: str = 'mode7'
    blank_s: float = 8.0
    savgol_enabled: bool = False
    savgol_window_ms: float = 10.0
    savgol_polyorder: int = 4
    processing: str = 'fast'
    block_s: float = 60.0
    # Zero matches the live detector's <= 4 kSa/s analysis stream. Raw stays intact.
    sample_stride: int = 0

    def savgol(self):
        return dict(enabled=self.savgol_enabled, window_ms=self.savgol_window_ms,
                    polyorder=self.savgol_polyorder)


def analyze_snapshot(time_s, frequency_hz, settings, thresholds=None, savgol=None,
                     profile='short', after_s=0.0):
    """Same blank, filtering, confirmation and detection code for both UIs."""
    if profile not in ['short'] + [f'mode{i}' for i in range(4, 11)]:
        raise ValueError('지원하지 않는 검출 모드입니다.')
    time_s = np.asarray(time_s, dtype=float)
    filtered, window = filter_frequency_ms(time_s, frequency_hz, **(savgol or {}))
    dt = float(np.median(np.diff(time_s))) if window else 0.0
    guard = (window // 2) * dt
    if profile.startswith('mode'):
        if thresholds is None:
            rows = calibrate_peak_detector(time_s, filtered, settings, guard)
        else:
            events = detect_peak_trains(time_s, filtered, settings, thresholds,
                                       int(profile[4:]), after_s, guard)
    else:
        if not np.isfinite(filtered).all():
            raise ValueError('단일 딥 검출에는 유한한 주파수가 필요합니다. 결측 구간을 확인하세요.')
        data = pd.DataFrame(dict(Time_s=time_s, Frequency_Hz=filtered))
        if thresholds is None:
            rows = calibrate_detector(data, settings)
        else:
            events = detect_calibrated(data, settings, thresholds)
    result = (dict(mode='calibration', thresholds=rows) if thresholds is None else
              dict(mode='detection', events=events, analyze_end=float(settings.analyze_end)))
    result.update(savgol_window_samples=window, savgol_effective_window_ms=1000 * window * dt)
    return result


def _add_unique(events, hit):
    # Accepted peak trains are disjoint; integration windows may overlap.
    multi=hit['family'].startswith('mode')
    starts = [event.get('first_peak_time_s', event.get('event_start_s', event['time_s']))
              if multi else event['time_s'] for event in events]
    at = bisect_left(starts, hit.get('first_peak_time_s', hit.get('event_start_s', hit['time_s']))
                    if multi else hit['time_s'])
    nearby = events[max(0, at - 1):at + 1]
    if multi:
        duplicate = any(peak_trains_overlap(hit, event) for event in nearby)
    else:
        duplicate = any(abs(hit['time_s'] - event['time_s']) < .30 for event in nearby)
    if not duplicate:
        events.insert(at, hit)


def signal_quality(time_s, frequency_hz):
    """Flag missing readings and long exact plateaus without changing detections."""
    invalid=0;gaps=0;plateaus=[];run_start=0
    dt=float(np.median(np.diff(time_s)))
    for left in range(0,len(time_s),250000):
        right=min(left+250000,len(time_s));x=frequency_hz[left:right]
        invalid+=int(np.count_nonzero(~np.isfinite(x)))
        lo=max(1,left)
        difference=np.diff(time_s[lo-1:right]);gaps+=int(np.count_nonzero(difference>1.5*dt))
        # Include the cross-chunk pair, and retain an unfinished constant run.
        changed=np.flatnonzero((frequency_hz[lo:right]!=frequency_hz[lo-1:right-1])|
                               (difference>1.5*dt))+lo
        if len(changed):
            starts=np.r_[run_start,changed[:-1]];ends=changed-1
            valid=(time_s[ends]-time_s[starts]>=1.)&np.isfinite(frequency_hz[starts])
            for start,end in zip(starts[valid],ends[valid]):
                plateaus.append(dict(start_s=float(time_s[start]),end_s=float(time_s[end]),
                                     frequency_hz=float(frequency_hz[start])))
            run_start=int(changed[-1])
    if time_s[-1]-time_s[run_start]>=1. and np.isfinite(frequency_hz[run_start]):
        plateaus.append(dict(start_s=float(time_s[run_start]),end_s=float(time_s[-1]),
                             frequency_hz=float(frequency_hz[run_start])))
    return dict(nonfinite_frequency_samples=invalid,time_gap_count=gaps,
                constant_frequency_intervals=plateaus)


def detect_offline(data, settings, options=None, thresholds=None, progress=None, cancelled=None):
    """Bounded block analysis or accelerated replay of live 0.25 s snapshots.

    Block overlap is context, never an independent event. Confirmation times
    own blocks, and accepted transits are deduplicated across block boundaries.
    """
    options = options or DetectionOptions()
    t = data.Time_s.to_numpy(dtype=float)
    f = data.Frequency_Hz.to_numpy(dtype=float)
    if len(t) < 30 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError('시간은 유한하고 증가해야 하며 최소 30표본이 필요합니다.')
    if options.processing not in ('fast', 'replay') or options.blank_s <= 0 or options.block_s <= 0:
        raise ValueError('분석 방식과 blank/블록 길이를 확인하세요.')
    # Use the entire timestamp axis when establishing sample spacing, including gaps.
    dt = float(np.round(np.median(np.diff(t)),12))
    stride = int(options.sample_stride) or max(1, int(np.ceil(1.0 / dt / 4000.0)))
    if stride < 1:
        raise ValueError('표본 간격 배수는 1 이상이어야 합니다.')
    if settings.analyze_end<=settings.analyze_start or settings.reference_end<=settings.reference_start:
        raise ValueError('분석 및 blank 기준 구간은 종료가 시작보다 커야 합니다.')
    t, f = t[::stride], f[::stride]
    blank_end = float(t[0] + options.blank_s)
    def check():
        if cancelled and cancelled():
            raise AnalysisCancelled()
    check()
    right = int(np.searchsorted(t, blank_end))
    if thresholds is None:
        if right < 30 or t[-1] < blank_end:
            raise ValueError('선택한 초기 blank 길이보다 기록이 짧습니다.')
        calibration = analyze_snapshot(t[:right], f[:right], settings,
                                       savgol=options.savgol(), profile=options.profile)
        thresholds = calibration['thresholds']
    else:
        calibration = dict(savgol_window_samples=0, savgol_effective_window_ms=0.)
    begin = max(float(settings.analyze_start), blank_end)
    end = min(float(settings.analyze_end), float(t[-1]))
    step = .25 if options.processing == 'replay' else float(options.block_s)
    # 18 s covers ten peaks at the slowest supported scale plus both margins.
    overlap = PEAK_LOOKBACK_S + (options.savgol_window_ms / 1000 if options.savgol_enabled else 0.)
    events = []
    previous = begin
    stop_times = np.arange(begin + step, end, step) if end > begin else []
    for stop in list(stop_times) + ([end] if end > begin else []):
        check()
        start = max(float(t[0]), (stop - 20.0 if options.processing == 'replay' else previous - overlap))
        lo = np.searchsorted(t, start)
        hi = np.searchsorted(t, stop, side='right')
        # In replay, honor live snapshot scheduling and its 0.35 s recheck region.
        scan_start = previous - (.35 if options.processing == 'replay' else 0.)
        scan_end = stop if options.profile.startswith('mode') else stop - .60
        if hi - lo >= 30 and scan_end > scan_start:
            result = analyze_snapshot(t[lo:hi], f[lo:hi],
                replace(settings, analyze_start=scan_start, analyze_end=scan_end),
                thresholds, options.savgol(), options.profile, blank_end)
            calibration.update({key: result[key] for key in
                                ('savgol_window_samples', 'savgol_effective_window_ms')})
            for hit in sorted(result['events'], key=lambda row: row.get('confirmed_at_s', row['time_s'])):
                _add_unique(events, hit)
        previous = stop if options.profile.startswith('mode') else scan_end
        if progress:
            progress(int(100 * (stop - begin) / max(end - begin, 1e-12)))
    check()
    changes = pressure_changes(data).Time_s.to_numpy(dtype=float)
    for hit in events:
        index = int(np.searchsorted(changes, hit['time_s'], side='right')) - 1
        hit.update(pressure_delay_s=float(hit['time_s'] - changes[index]) if index >= 0 else np.nan,
                   status='미검토', note='', algorithm_version=ALGORITHM_VERSION,
                   depth_metric='peak_prominence' if options.profile.startswith('mode') else 'local_depth',
                   depth_signal_source='SG' if options.savgol_enabled else 'raw',
                   detection_sample_stride=stride,
                   savgol_enabled=options.savgol_enabled,
                   savgol_polyorder=options.savgol_polyorder,
                   savgol_window_samples=calibration['savgol_window_samples'])
        if options.profile.startswith('mode'):
            hit['peak_prominence_hz'] = hit['depth_hz']
    report = dict(calibration)
    report.update(version=ALGORITHM_VERSION, options=asdict(options), sample_stride=stride,
                  thresholds=thresholds,signal_quality=signal_quality(t,f))
    report.pop('mode', None)
    return sorted(events, key=lambda row: row['time_s']), thresholds, report
