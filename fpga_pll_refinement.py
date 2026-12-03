"""Bounded closed-loop phase search; never optimizes while recording particles."""
from dataclasses import replace
from pathlib import Path
from datetime import datetime
import csv
import json
import time

import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal
from fpga_registers import pll_update_rate_hz
from pll_validation import PLLValidationSettings, stability_metrics, stability_reason_text
from fpga_peak_verification import PEAK_CHECK_ORDER, interleaved_peak_report


class PeakSelectionError(ValueError):
    def __init__(self, message, reason, details=None):
        super().__init__(message)
        self.reason = reason
        self.details = details


def peak_groups(rows):
    """Describe the thresholded candidate groups without merging any gaps."""
    data = sorted(rows, key=lambda r:r["offset_turns"])
    amp = np.array([r["amplitude_counts"] for r in data])
    noise = np.array([r["amplitude_uncertainty_counts"] for r in data])
    differences = np.diff(np.unique(amp))
    quantum = float(np.min(differences)) if len(differences) else 0.
    tolerance = max(.5*quantum, 2*float(np.max(noise)), np.finfo(float).eps)
    top = np.flatnonzero(amp >= np.max(amp)-tolerance)
    groups = np.split(top, np.flatnonzero(np.diff(top)>1)+1)
    return dict(groups=[g.tolist() for g in groups], quantum_counts=quantum,
                tolerance_counts=tolerance,
                required_contrast_counts=max(1.5*quantum,3*float(np.max(noise)),np.finfo(float).eps))


def repeated_edge_rise(history):
    """Weak, repeated edge rise can justify searching farther, never accepting a peak."""
    if len(history) < 2:
        return {}
    pair = history[-2:]
    if any(r.get("selection_failure_reason") != "noise" for r in pair):
        return {}
    if pair[0]["half_width_turns"] != pair[1]["half_width_turns"]:
        return {}
    evidence = {}
    for side, index in (("left", 0), ("right", -1)):
        observations = []
        for record in pair:
            rows = sorted(record["rows"], key=lambda r:r["offset_turns"])
            center, edge = rows[len(rows)//2], rows[index]
            midpoint = rows[len(rows)//4 if side == "left" else 3*len(rows)//4]
            ref, end = record["reference"], record["end_reference"]
            drift = abs(end["amplitude_counts"]-ref["amplitude_counts"])
            limit = max(1., drift, 3*max(r["amplitude_uncertainty_counts"]
                                         for r in (center,edge,ref,end)))
            rise = edge["amplitude_counts"]-center["amplitude_counts"]
            consistent = (rise > limit and
                          center["amplitude_counts"]-limit <= midpoint["amplitude_counts"] <= edge["amplitude_counts"])
            observations.append(dict(rise_counts=rise,limit_counts=limit,consistent=bool(consistent)))
        if all(o["consistent"] for o in observations):
            evidence[side] = observations
    return evidence


def compare_peak_splits(history):
    """Compare the same lobes/valleys in two fresh, drift-checked full scans.

    Thresholds express empirical repeatability, not confidence probabilities.
    One scan can only request another observation; it never authorizes merging.
    """
    current = sorted(history[-1]["rows"], key=lambda r:r["offset_turns"])
    geometry = peak_groups(current)
    evidence = dict(status="pending", groups=geometry["groups"], gaps=[],
                    observations=min(2,len(history)))
    if len(history)<2:
        return evidence
    previous = sorted(history[-2]["rows"], key=lambda r:r["offset_turns"])
    if (len(previous)!=len(current) or
            not np.allclose([r["offset_turns"] for r in previous],
                            [r["offset_turns"] for r in current],rtol=0,atol=1e-12)):
        raise ValueError("Incompatible repeated delay grids")
    for left,right in zip(geometry["groups"][:-1],geometry["groups"][1:]):
        gap=list(range(left[-1]+1,right[0]))
        observations=[]
        for rows in (previous,current):
            l=max(left,key=lambda i:rows[i]["amplitude_counts"])
            r=max(right,key=lambda i:rows[i]["amplitude_counts"])
            v=min(gap,key=lambda i:rows[i]["amplitude_counts"])
            drop=min(rows[l]["amplitude_counts"],rows[r]["amplitude_counts"])-rows[v]["amplitude_counts"]
            repeatability=max(rows[i]["amplitude_uncertainty_counts"] for i in left+gap+right)
            threshold=max(3*repeatability,1.5*peak_groups(rows)["quantum_counts"],np.finfo(float).eps)
            observations.append(dict(valley_offset_turns=rows[v]["offset_turns"],
                left_peak_offset_turns=rows[l]["offset_turns"],right_peak_offset_turns=rows[r]["offset_turns"],
                valley_depth_counts=drop,repeatability_counts=repeatability,
                separation_threshold_counts=threshold,resolved=bool(drop>threshold)))
        flags=[o["resolved"] for o in observations]
        status="separated" if all(flags) else "mergeable" if not any(flags) else "uncertain"
        evidence["gaps"].append(dict(indices=gap,status=status,observations=observations))
    states=[g["status"] for g in evidence["gaps"]]
    evidence["status"]=("separated" if "separated" in states else
                        "mergeable" if states and all(s=="mergeable" for s in states) else "uncertain")
    return evidence


def split_summary(evidence, center):
    """Compact measured evidence for status text; full rounds remain in JSON."""
    parts=[]
    for gap in evidence["gaps"]:
        latest=gap["observations"][-1]
        parts.append(f"delay={(center+latest['left_peak_offset_turns'])%1:.7f}/"
                     f"{(center+latest['right_peak_offset_turns'])%1:.7f}; "
                     f"valley depth={latest['valley_depth_counts']:.1f} counts; "
                     f"limit={latest['separation_threshold_counts']:.1f} counts")
    return " | ".join(parts)+f"; observations={evidence['observations']}"


def magnitude_repeatability(values, block_size):
    """Spread of fixed acquisition-window medians, independent of UDP framing.

    This is empirical repeatability, not a confidence interval. In particular,
    do not divide by sqrt(raw samples) or assume adjacent blocks independent.
    """
    values = np.asarray(values, dtype=float)
    if block_size < 1 or len(values) < 4*block_size or not np.all(np.isfinite(values)):
        raise ValueError("Invalid magnitude repeatability windows")
    medians = np.median(values.reshape(-1, block_size), axis=1)
    center = float(np.median(medians))
    spread = max(float(np.std(medians, ddof=1)),
                 float(1.4826*np.median(abs(medians-center))),
                 float(np.ptp(medians)/2))
    return center, spread, medians.tolist()


def select_amplitude_peak(rows, center, half_width, *, merge_gaps=False):
    """Require an interior, resolved peak, rather than a noisy/edge maximum."""
    data = sorted(rows, key=lambda r: r["offset_turns"])
    amp = np.array([r["amplitude_counts"] for r in data])
    noise = np.array([r["amplitude_uncertainty_counts"] for r in data])
    if (len(data) < 5 or not np.all(np.isfinite(amp)) or np.min(amp) <= 0
            or not np.all(np.isfinite(noise)) or np.min(noise) < 0):
        raise ValueError("진폭 데이터가 부족하거나 유효하지 않습니다.")
    # The deployed magnitude stream has quantized plateaus. An argmax picks
    # the first equal sample, often an artificial boundary point.
    geometry=peak_groups(data)
    quantum=geometry["quantum_counts"]
    tolerance=geometry["tolerance_counts"]
    top=np.flatnonzero(amp>=np.max(amp)-tolerance)
    raw_top=np.flatnonzero(amp==np.max(amp))
    required=max(1.5*quantum,3*float(np.max(noise)),np.finfo(float).eps)
    # An edge made equal only by the noise tolerance needs more acquisition,
    # whereas a resolved maximum actually at an edge needs a wider search.
    if ((0 in raw_top or len(data)-1 in raw_top) and np.ptp(amp)>required):
        raise PeakSelectionError("진폭 최대 구간이 탐색 경계에 닿습니다. 더 넓은 범위 확인이 필요합니다.", "boundary")
    contrast=float(np.max(amp)-max(amp[0],amp[-1]))
    if contrast <= required or 0 in top or len(data)-1 in top:
        raise PeakSelectionError("잡음/양자화 때문에 진폭 최대점을 구별할 수 없습니다. " +
                                 f"contrast={contrast:.1f} counts; required>{required:.1f} counts", "noise")
    if len(top)==0 or np.any(np.diff(top)>1):
        if not merge_gaps:
            raise PeakSelectionError("진폭 최대 구간이 여러 개로 분리되어 있습니다.", "split",geometry)
        top=np.arange(int(top[0]),int(top[-1])+1)
    # A merged valley is eligible only when it remains indistinguishable from
    # the maximum AND is measurably higher than both measured search edges.
    eligible=[int(i) for i in top if amp[i]>=np.max(amp)-required and
              amp[i]-max(amp[0],amp[-1])>required]
    if not eligible:
        raise PeakSelectionError("잡음/양자화 때문에 진폭 최대점을 구별할 수 없습니다. ","noise")
    best=min(eligible,key=lambda i:abs(data[i]["offset_turns"]))
    # Both edges must be measurably lower, allowing the one-bin rounding
    # uncertainty of magnitude counts instead of imposing a 0.1% floor.
    if abs(data[best]["offset_turns"]) > half_width:
        raise ValueError("선택 delay가 허용 범위를 벗어났습니다.")
    return dict(delay_turns=(center+data[best]["offset_turns"]) % 1,
                contrast_counts=float(contrast), peak=data[best],
                selected_contrast_counts=float(amp[best]-max(amp[0],amp[-1])),
                selection=("nearest original delay within repeat-confirmed merged plateau" if merge_gaps else
                           "nearest original delay within resolved maximum plateau"),
                plateau_low_turns=float(data[int(top[0])]["offset_turns"]),
                plateau_high_turns=float(data[int(top[-1])]["offset_turns"]),
                magnitude_quantum_estimate_counts=quantum,tolerance_counts=tolerance)


class ClosedLoopDelayWorker(QThread):
    completed = pyqtSignal(object)
    failed = pyqtSignal(str)
    progress = pyqtSignal(str)
    diagnostic = pyqtSignal(object)

    def __init__(self, controller, *, half_width=1/128, points=17, settle_s=.4,
                 directory=None, validation_settings=None):
        super().__init__()
        self.validation_settings = validation_settings or PLLValidationSettings()
        self.validation_settings.validate()
        self.controller = controller
        self.half_width, self.points, self.settle_s = half_width, points, settle_s
        self.directory = Path(directory or Path(__file__).parent/"diagnostics")
        self.cancelled = False
        self._amplitude_window_s = .05
        self._search_deadline = None

    def stop(self):
        self.cancelled = True

    def _check(self):
        if self.cancelled:
            raise RuntimeError("폐루프 delay 탐색 중지")
        if self._search_deadline is not None and self._now() >= self._search_deadline:
            raise RuntimeError(f"폐루프 delay 탐색 제한 시간 초과 ({self.validation_settings.search_timeout_s:g} s): 최대점을 확인하지 못했습니다.")
        receiver = self.controller.receiver
        if receiver is not None and receiver.error is not None:
            raise RuntimeError(f"UDP 수신 실패: {receiver.error}")
        if self.controller.dropped_local_batches:
            raise RuntimeError("UDP 로컬 큐 누락 발생: 탐색 결과를 적용하지 않습니다.")

    def _wait(self, seconds):
        end = time.monotonic()+seconds
        while time.monotonic() < end:
            self._check()
            self.msleep(10)

    def _now(self):
        return time.monotonic()

    def _magnitude_layout(self, count=512):
        rate = pll_update_rate_hz(self.controller.last_parameters.cic_rate)
        # Always lengthen the acquisition on retry, including at low rates
        # where the minimum 512 samples already spans more than 50 ms.
        scale = max(1, int(round(self._amplitude_window_s/.05)))
        return rate, max(count, int(np.ceil(rate*.05)))*scale

    def _stabilize(self, p, report):
        """Observe fixed-delay magnitude with AGC off before comparing delays.

        Require a full configured window and at least five observations.
        The end-to-end scan drift check remains independently mandatory.
        """
        policy = self.validation_settings
        start = self._now()
        rate, block_size = self._magnitude_layout()
        report.update(samples=[], accepted=False, timeout_s=policy.timeout_s, window_s=policy.window_s,
                      range_limit_fraction=policy.range_limit_fraction,
                      projected_drift_limit_fraction=policy.projected_drift_limit_fraction,
                      minimum_observations=policy.minimum_observations,
                      repeatability_is_stability_gate=False,
                      scan_duration_estimate_s=max(20., (self.points+2)*(2*self.settle_s+4*block_size/rate)))
        self._point(p, 0)
        while True:
            self._check()
            amplitude, uncertainty = self._samples()
            elapsed = self._now()-start
            if not np.isfinite(amplitude) or not np.isfinite(uncertainty) or not 0 < amplitude < .98*(2**32-1):
                raise RuntimeError("진폭 신호가 0 또는 포화 상태입니다.")
            report["samples"].append(dict(elapsed_s=elapsed, amplitude_counts=amplitude,
                                          amplitude_uncertainty_counts=uncertainty))
            report.update(stability_metrics(report["samples"], policy, report["scan_duration_estimate_s"]))
            report["elapsed_s"] = elapsed
            if report["metrics_computed"]:
                detail = (f"range={report['range_fraction']:.2%} / {policy.range_limit_fraction:.2%}; "
                          f"projected drift={report['projected_drift_fraction']:.2%} / {policy.projected_drift_limit_fraction:.2%}; "
                          f"{report['observation_count']}개 / {report['observed_window_s']:.1f} s; {stability_reason_text(report['reason'])}")
            else:
                detail = (f"관측값 {report['observation_count']}/{policy.minimum_observations}개; "
                          f"관측 시간 {report['observed_window_s']:.1f}/{policy.window_s:.1f} s — 판정 대기")
            prefix = "AGC 해제 후 " if p.mode.enable_agc else "AGC 꺼짐 · "
            self.progress.emit(prefix + f"진폭 안정화 {elapsed:.1f}/{policy.timeout_s:g} s · " + detail)
            self.diagnostic.emit(dict(kind="stability", **{k:v for k,v in report.items() if k != "samples"}))
            if report["accepted"]:
                return
            if elapsed >= policy.timeout_s:
                raise RuntimeError(prefix + "진폭 안정화 시간 초과: " + f"A={amplitude:.0f} counts; " + detail)
            self._wait(.5)
            self.controller.drain_stream(1000)

    def _signal(self, parameters, signal):
        self._selected_signal = signal
        # Switch only the selected UDP signal. Do not reconfigure/restart PLL.
        self.controller.stop_stream()
        self.controller.start_stream(signal="unsigned" if signal == 2 else "frequency")
        self.controller.write_named("mode", replace(parameters.mode, signal_of_interest=signal,
                                   enable_agc=False, run=True, send_data_to_pc=True).encode())
        self._wait(self.settle_s)
        self.controller.drain_stream(1000)

    def _samples(self, count=512):
        values, blocks = [], []
        magnitude = self._selected_signal == 2
        if magnitude:
            rate, block_size = self._magnitude_layout(count)
            count = 4*block_size
        deadline = time.monotonic()+max(3., count/rate*2+1 if magnitude else 3.)
        while len(values) < count and time.monotonic() < deadline:
            self._check()
            for batch in self.controller.drain_stream(100):
                if batch.channel != self.controller.channel:
                    continue
                x = np.asarray(batch.values, float)
                if batch.missing_packets or batch.sequence_classification in ("gap", "restart"):
                    raise RuntimeError("UDP 데이터 연속성 오류")
                if len(x):
                    take = x[:max(0, count-len(values))]
                    if len(take):
                        values.extend(take.tolist())
                        blocks.append(float(np.median(take)))
            self.msleep(5)
        if len(values) < count:
            raise TimeoutError("FPGA 데이터 수신 부족")
        v = np.asarray(values[:count])
        if not np.all(np.isfinite(v)):
            raise RuntimeError("유효하지 않은 수신값")
        if magnitude:
            center, uncertainty, medians = magnitude_repeatability(v, block_size)
            self._last_amplitude_measurement = dict(block_samples=block_size,
                block_medians=medians, nominal_block_duration_s=block_size/rate,
                raw_sample_count=count, repeatability_counts=uncertainty,
                method="spread of four fixed-duration-window medians; no sqrt(N) division")
            return center, uncertainty
        uncertainty = max(float(np.std(blocks, ddof=1)) if len(blocks)>1 else 0,
                          float(1.4826*np.median(abs(v-np.median(v)))))
        return float(np.median(v)), uncertainty

    def _point(self, p, offset):
        self._check()
        delay = (p.pll_delay_turns+offset) % 1
        self.controller.write_named("delay", round(delay*(2**32-1)))
        self._signal(p, 0)
        freq, jitter = self._samples()
        margin = .02*(p.maximum_frequency_hz-p.minimum_frequency_hz)
        # Stay near the selected resonance, never jump to a neighboring mode.
        allowed = min(.25*p.frequency_hz/p.resonator_q,
                      .45*(p.maximum_frequency_hz-p.minimum_frequency_hz))
        if not p.minimum_frequency_hz+margin < freq < p.maximum_frequency_hz-margin:
            raise RuntimeError("PLL 주파수가 capture range 경계에 도달했습니다.")
        if abs(freq-p.frequency_hz) > allowed or jitter > allowed/4:
            raise RuntimeError("선택 공진 부근의 안정적인 추적을 확인하지 못했습니다.")
        self._signal(p, 2)
        amplitude_started = self._now()
        amplitude, uncertainty = self._samples()
        amplitude_time = (amplitude_started+self._now())/2
        if amplitude <= 0 or amplitude >= .98*(2**32-1):
            raise RuntimeError("진폭 신호가 0 또는 포화 상태입니다.")
        return dict(offset_turns=float(offset), delay_turns=delay, frequency_hz=freq,
                    frequency_jitter_hz=jitter, amplitude_counts=amplitude,
                    amplitude_uncertainty_counts=uncertainty,
                    amplitude_host_monotonic_s=amplitude_time,
                    amplitude_measurement=getattr(self,"_last_amplitude_measurement",None))

    def _scan(self, p, width, record):
        reference = self._point(p, 0)
        record["reference"] = reference
        offsets=np.linspace(-width,width,self.points)
        order=sorted(offsets,key=lambda x:(abs(x),x))
        if record.get("reverse_order", record.get("measurement_round",1)%2==0):
            order.reverse()
        record["acquisition_order_offsets"]=[float(x) for x in order]
        for i,offset in enumerate(order):
            self.progress.emit(f"폐루프 delay 탐색 {record['range_attempt']}회 {i+1}/{self.points} · ±{width:.6f} turn")
            point = self._point(p,float(offset))
            point["offset_turns"] = float(offset)
            record["rows"].append(point)
        end_reference=self._point(p,0)
        record["end_reference"]=end_reference
        record["peak_geometry"] = peak_groups(record["rows"])
        self.diagnostic.emit(dict(kind="peak_scan", rows=[dict(r) for r in record["rows"]],
                                  geometry=record["peak_geometry"], measurement_round=record.get("measurement_round",1)))
        change = end_reference["amplitude_counts"]-reference["amplitude_counts"]
        # Noise must never grant permission for additional physical drift.
        limit = self.validation_settings.scan_drift_limit_fraction*reference["amplitude_counts"]
        record["drift"] = dict(change_counts=change,
            change_fraction=change/reference["amplitude_counts"], limit_counts=limit,
            limit_fraction=self.validation_settings.scan_drift_limit_fraction)
        if abs(change) > limit:
            raise RuntimeError("탐색 전후 진폭 drift가 커서 최대점을 신뢰할 수 없습니다." +
                f" A: {reference['amplitude_counts']:.0f} -> {end_reference['amplitude_counts']:.0f} counts; " +
                f"drift={change/reference['amplitude_counts']:+.2%}, limit={self.validation_settings.scan_drift_limit_fraction:.2%}")

    def _verify_peak_candidate(self, p, result, record):
        peak = result["peak"]
        width = record["half_width_turns"]
        offsets = dict(left=-width, candidate=peak["offset_turns"], right=width)
        if not offsets["left"] < offsets["candidate"] < offsets["right"]:
            raise ValueError("Candidate must be inside the measured delay range")
        samples = []
        # Save partial raw observations even on cancellation, UDP loss or timeout.
        check = dict(scan_point=peak, measurements=samples, accepted=False,
                     method="interleaved_candidate_edge_contrasts")
        record["candidate_verification"] = check
        for index, role in enumerate(PEAK_CHECK_ORDER):
            self._check()
            self.progress.emit(f"최대점 교차 검증 {index+1}/{len(PEAK_CHECK_ORDER)} · {role}")
            start = self._now()
            point = dict(self._point(p, offsets[role]))
            point.setdefault("amplitude_host_monotonic_s", (start+self._now())/2)
            point.update(role=role,offset_turns=float(offsets[role]))
            samples.append(point)
        check.update(interleaved_peak_report(samples,
            result["magnitude_quantum_estimate_counts"],
            self.validation_settings.scan_drift_limit_fraction))
        worst = max(check["candidate_repeats"],
                    key=lambda r:abs(r["change_counts"])/r["limit_counts"])
        check.update(repeated_point=samples[-1],change_counts=worst["change_counts"],
                     limit_counts=worst["limit_counts"],
                     scan_to_final_change_counts=samples[-1]["amplitude_counts"]-peak["amplitude_counts"])
        result.update(reference=record["reference"], end_reference=record["end_reference"],
                      verification=samples[-1], verification_limit_counts=worst["limit_counts"],
                      verification_change_counts=worst["change_counts"],
                      verification_accepted=check["accepted"], peak_verification=check)
        self.diagnostic.emit(dict(kind="peak_verification", report=check))
        if check["accepted"]:
            result["scan_peak"] = peak
            result["peak"] = {k:v for k,v in samples[-1].items() if k != "role"}
            result["selected_contrast_counts"] = min(c["contrast_counts"] for c in check["comparisons"])
            return None
        smallest = min(check["comparisons"], key=lambda c:c["contrast_counts"]-c["required_contrast_counts"])
        return ("선택 진폭 최대점 재측정 불일치: " +
                f"cross contrast={smallest['contrast_counts']:.2f} counts; "
                f"required>{smallest['required_contrast_counts']:.2f} counts; " +
                ", ".join(check["failure_reasons"]))

    def _retry_peak_candidate(self, p, result, record, mismatch, attempts, stabilizations):
        width = record["half_width_turns"]
        first_range = record["range_attempt"]
        reverse = not record.get("reverse_order", record["measurement_round"]%2 == 0)
        self._amplitude_window_s = min(.2, 2*self._amplitude_window_s)
        for range_attempt in range(first_range, 4):
            self.progress.emit(mismatch + " · 같은 범위를 역순으로 한 번 더 탐색")
            next_round = record["measurement_round"]+1 if range_attempt == first_range else 1
            stabilization = dict(attempt=range_attempt, measurement_round=next_round,
                                 verification_retry=True)
            stabilizations.append(stabilization)
            self._stabilize(p, stabilization)
            retry = dict(half_width_turns=width, rows=[], range_attempt=range_attempt,
                         measurement_round=next_round, verification_retry=True,
                         reverse_order=reverse, amplitude_window_requested_s=self._amplitude_window_s)
            attempts.append(retry)
            self._scan(p,width,retry)
            try:
                result = select_amplitude_peak(retry["rows"],p.pll_delay_turns,width)
            except PeakSelectionError as exc:
                retry.update(selection_error=str(exc), selection_failure_reason=exc.reason,
                             selection_details=exc.details)
                if exc.reason == "boundary" and range_attempt < 3 and width < 1/32:
                    retry["range_expansion_reason"] = "boundary_after_verification"
                    width = min(2*width,1/32)
                    reverse = not reverse
                    self.progress.emit("최대점 재탐색 경계 도달 · 탐색 범위 확대")
                    continue
                raise RuntimeError(mismatch + " · 재탐색 실패: " + str(exc)) from exc
            result["search_half_width_turns"] = width
            mismatch = self._verify_peak_candidate(p, result, retry)
            if mismatch:
                raise RuntimeError(mismatch)
            return result, retry
        raise RuntimeError(mismatch)

    def run(self):
        p = self.controller.last_parameters
        rows, result, error = [], None, None
        attempts=[]
        stabilizations=[]
        selected = None
        try:
            if p is None or not p.mode.run or p.mode.run_nco_at_fixed_frequency:
                raise RuntimeError("PLL tracking이 먼저 실행되어야 합니다.")
            if not 0 < self.half_width <= 1/32 or self.points < 5 or self.points % 2 != 1:
                raise ValueError("탐색 반폭은 0..1/32 turn, 점 수는 5 이상의 홀수여야 합니다.")
            self.settle_s=max(self.settle_s,5*p.resonator_q/(np.pi*p.frequency_hz),
                              5/(2*np.pi*p.loop_bandwidth_hz))
            # AGC off during comparison, drive/NCO gain unchanged.
            self._search_deadline = self._now()+self.validation_settings.search_timeout_s
            width=self.half_width
            for attempt in range(3):
                range_history=[]
                # Repeat noisy comparisons at the same offsets, acquiring
                # longer windows; a resolved boundary or repeatable edge rise
                # can request a wider search, never waive peak verification.
                for measurement_round in range(3):
                    self._amplitude_window_s = .05*2**measurement_round
                    rows=[]
                    stabilization = dict(attempt=attempt+1,measurement_round=measurement_round+1)
                    stabilizations.append(stabilization)
                    self._stabilize(p, stabilization)
                    record = dict(half_width_turns=width,rows=rows,range_attempt=attempt+1,
                                  measurement_round=measurement_round+1,
                                  amplitude_window_requested_s=self._amplitude_window_s)
                    attempts.append(record)
                    self._scan(p,width,record)
                    range_history.append(record)

                    try:
                        result=select_amplitude_peak(rows,p.pll_delay_turns,width)
                        if any(r.get("selection_failure_reason")=="split" for r in range_history[:-1]):
                            record["split_resolution"]=dict(status="unique_after_repeat",observations=len(range_history))
                            result["split_resolution"]=record["split_resolution"]
                            self.progress.emit("반복 측정에서 하나의 진폭 최대 구간 확인")
                        break
                    except PeakSelectionError as exc:
                        record["selection_error"]=str(exc)
                        record["selection_failure_reason"]=exc.reason
                        record["selection_details"]=exc.details
                        if exc.reason == "split":
                            evidence=compare_peak_splits(range_history)
                            record["split_resolution"]=evidence
                            if evidence["status"]=="mergeable":
                                result=select_amplitude_peak(rows,p.pll_delay_turns,width,merge_gaps=True)
                                result["split_resolution"]=evidence
                                result["split_summary"]=split_summary(evidence,p.pll_delay_turns)
                                self.progress.emit("반복 측정에서 후보 사이 차이를 구별하지 못해 최대 구간 통합")
                                break
                            if evidence["status"]=="separated":
                                raise RuntimeError("반복 측정에서도 진폭 최대 후보가 분리됩니다."+
                                                   " "+split_summary(evidence,p.pll_delay_turns))
                            if measurement_round < 2:
                                self.progress.emit("분리된 최대 후보와 골짜이 재측정 · " + f"{measurement_round+2}/3")
                                continue
                            raise RuntimeError("반복 측정 후에도 잡음 때문에 최대 구간을 구별할 수 없습니다."+
                                               " "+split_summary(evidence,p.pll_delay_turns))
                        if exc.reason == "noise":
                            edge_evidence = repeated_edge_rise(range_history)
                            if edge_evidence and attempt < 2 and width < 1/32:
                                record["edge_rise_expansion"] = edge_evidence
                                width=min(2*width,1/32)
                                self.progress.emit("반복 측정에서 경계 쪽 진폭 상승 · 탐색 범위 확대")
                                break
                            if measurement_round < 2:
                                self.progress.emit("잡음 때문에 최대점 추가 측정 · " + f"{measurement_round+2}/3")
                                continue
                        if exc.reason == "boundary" and attempt < 2 and width < 1/32:
                            width=min(2*width,1/32)
                            break
                        raise
                if result is not None:
                    break
            result["search_half_width_turns"]=width
            mismatch = self._verify_peak_candidate(p, result, record)
            if mismatch:
                result, record = self._retry_peak_candidate(
                    p, result, record, mismatch, attempts, stabilizations)
                rows = record["rows"]
            result["validation_settings"] = self.validation_settings.to_dict()
            self.diagnostic.emit(dict(kind="selected_peak", peak=result["peak"]))
            selected = result["delay_turns"]
            result["context"]=dict(center_hz=p.frequency_hz,cic_rate=p.cic_rate,
                                   drive_fraction=p.drive_amplitude_fraction,agc=p.mode.enable_agc,
                                   pi_gain_scale=p.pi_gain_scale)
        except Exception as exc:
            error = str(exc)
        finally:
            self._search_deadline = None
            if p is not None:
                try:
                    self.controller.stop_stream()
                    self.controller.write_named("delay", round((selected if selected is not None else p.pll_delay_turns)*(2**32-1)))
                    restored_mode=replace(p.mode,run=False,send_data_to_pc=False) if self.cancelled else p.mode
                    self.controller.write_named("mode", restored_mode.encode())
                    self.controller.last_parameters = replace(p,mode=restored_mode,
                        pll_delay_turns=selected if selected is not None else p.pll_delay_turns)
                    if self.cancelled:
                        self.controller.stop_output()
                    else:
                        self.controller.start_stream(signal="frequency")
                except Exception as exc:
                    error = f"PLL delay/mode 복구 실패: {exc}"
                    try:
                        self.controller.stop_output()
                    except Exception as stop_exc:
                        error += f"; 출력 정지 실패: {stop_exc}"
            try:
                self.directory.mkdir(parents=True, exist_ok=True)
                stem = self.directory/f"fpga_delay_peak_{datetime.now():%Y%m%d_%H%M%S_%f}"
                metadata = dict(schema_version=5, validation_settings=self.validation_settings.to_dict(),accepted=error is None, error=error, result=result, rows=rows,attempts=attempts,
                                stabilizations=stabilizations,
                                agc_during_search=False, original_agc=p.mode.enable_agc if p else None,
                                original_delay=p.pll_delay_turns if p else None,
                                center_frequency_hz=p.frequency_hz if p else None,
                                cic_rate=p.cic_rate if p else None,
                                drive_fraction=p.drive_amplitude_fraction if p else None,
                                resonator_q=p.resonator_q if p else None,
                                target_bandwidth_hz=p.loop_bandwidth_hz if p else None,
                                half_width_turns=self.half_width,points=self.points,
                                settle_s=self.settle_s,
                                uncertainty_method="empirical spread of fixed-duration magnitude-window medians; not a confidence interval",
                                search_timeout_s=self.validation_settings.search_timeout_s,
                                drift_limit_fraction=self.validation_settings.scan_drift_limit_fraction,
                                sampling="sequential frequency and unsigned magnitude; no simultaneous sampling")
                stem.with_suffix(".json").write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding="utf-8")
                if rows:
                    with stem.with_suffix(".csv").open("w",newline="",encoding="utf-8-sig") as f:
                        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
                if result:
                    result["path"] = str(stem.with_suffix(".json"))
            except Exception as exc:
                error = error or f"탐색 기록 저장 실패: {exc}"
        if error:
            self.failed.emit(error)
        else:
            self.completed.emit(result)
