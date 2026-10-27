"""Fixed-grid FPGA experiments with single-factor or Cartesian conditions."""
from dataclasses import dataclass, asdict, replace
from pathlib import Path
from datetime import datetime, timezone
import csv
import json
import math
import random
import time
from itertools import product

import numpy as np
from PyQt5.QtCore import QThread, Qt, pyqtSignal

from fpga_auto_sweep import frequency_grid, write_json
from fpga_backend import FPGAController
from fpga_resonance_gui import SweepWorker
from resonance_fit import fit_complex_resonance, assess_fit_quality
from sweep_diagnostics import save_diagnostics


VARIABLES = {"drive": "Drive (FS)", "settle": "주파수별 정착시간 (s)",
             "samples": "포인트당 샘플 수"}
FIELDS = ("id", "value", "repeat", "drive", "settle", "samples", "status", "points",
          "elapsed_s", "peak_hz", "max_amplitude", "f0_hz", "q", "fit_accepted",
          "mean_sem", "transport_flags", "min_samples", "max_samples", "mean_acquisition_s",
          "started_at_utc", "finished_at_utc", "error", "fit_notes", "folder")


@dataclass(frozen=True)
class ParameterSweepSettings:
    variable: str = "drive"
    values: tuple = (0.3, 0.5, 0.7)
    low_hz: float = 4700
    high_hz: float = 5100
    step_hz: float = 1
    settle_s: float = .1
    samples: int = 512
    repeats: int = 1
    randomize: bool = False
    seed: int = 0
    condition_settle_s: float = 1
    drive_values: tuple = (0.3, 0.5, 0.7)
    settle_values: tuple = (.05, .1, .2)
    sample_values: tuple = (128, 256, 512)

    def axes(self):
        if self.variable == 'all':
            return dict(drive=self.drive_values, settle=self.settle_values, samples=self.sample_values)
        return {self.variable: self.values}

    def condition_values(self):
        return tuple(range(1, math.prod(len(v) for v in self.axes().values())+1)) if self.variable == 'all' else self.values

    def validate(self):
        if self.variable not in (*VARIABLES, 'all'):
            raise ValueError("변경 변수를 선택하세요.")
        for variable, values in self.axes().items():
            minimum = 1 if self.variable == 'all' else 2
            if not minimum <= len(values) <= 100 or len(set(values)) != len(values):
                raise ValueError("각 변수에 중복 없는 값 목록이 필요합니다 (조합 모드 1~100개, 단일 변수 2~100개).")
            for value in values:
                if not math.isfinite(value):
                    raise ValueError("조건값은 유한한 숫자여야 합니다.")
                if variable == "drive" and not 0 <= value <= 1:
                    raise ValueError("Drive는 0~1 FS입니다 (전압 단위 아님).")
                if variable == "settle" and not .05 <= value <= 60:
                    raise ValueError("주파수별 정착시간은 0.05~60초입니다.")
                if variable == "samples" and int(value) != value:
                    raise ValueError("샘플 수는 정수여야 합니다.")
                if variable == "samples" and not 1 <= value <= 100000:
                    raise ValueError("샘플 수는 1~100,000입니다.")
        count = math.prod(len(v) for v in self.axes().values())
        if not isinstance(self.repeats, int) or not 1 <= self.repeats <= 100 or count*self.repeats > 2000:
            raise ValueError("반복은 1~100회, 전체 측정은 2,000회 이하여야 합니다.")
        if not math.isfinite(self.condition_settle_s) or not 0 <= self.condition_settle_s <= 600:
            raise ValueError("조건 변경 대기시간은 0~600초입니다.")
        if not math.isfinite(self.settle_s) or not .05 <= self.settle_s <= 60:
            raise ValueError("기준 정착시간은 0.05~60초입니다.")
        if int(self.samples) != self.samples or not 1 <= self.samples <= 100000:
            raise ValueError("기준 샘플 수는 1~100,000 정수입니다.")
        if self.step_hz < 12500000/2**32:
            raise ValueError("주파수 간격이 NCO 분해능보다 작습니다.")
        return frequency_grid(self.low_hz, self.high_hz, self.step_hz)


def build_runs(settings, parameters):
    settings.validate()
    parameters.validate()
    rng = random.Random(settings.seed)
    if settings.variable == 'all':
        conditions = [(index, dict(drive=float(d), settle=float(t), samples=int(n)))
                      for index, (d, t, n) in enumerate(product(settings.drive_values,
                              settings.settle_values, settings.sample_values), 1)]
    else:
        conditions = []
        for value in settings.values:
            condition = dict(drive=parameters.drive_amplitude_fraction,
                             settle=settings.settle_s, samples=settings.samples)
            condition[settings.variable] = int(value) if settings.variable == 'samples' else float(value)
            conditions.append((value, condition))
    runs = []
    for repeat in range(1, settings.repeats+1):
        values = list(conditions)
        if settings.randomize:
            rng.shuffle(values)
        for value, condition in values:
            index = len(runs)+1
            runs.append(dict(id=index, value=value, repeat=repeat, **condition,
                             folder=f"run_{index:04d}", status="pending", fit_accepted=False))
    return runs


def summarize(runs, values):
    """Sample SD across completed repeats; f0/Q include accepted fits only."""
    result = []
    for value in values:
        rows = [r for r in runs if r['value'] == value and r['status'] == 'complete']
        condition = next((r for r in runs if r['value'] == value), {})
        row = dict(value=value, completed=len(rows), **{key: condition.get(key) for key in VARIABLES})
        for key in ('max_amplitude', 'elapsed_s', 'mean_sem', 'f0_hz', 'q'):
            numbers = [r[key] for r in rows if r.get(key) is not None and np.isfinite(r[key])
                       and (key not in ('f0_hz', 'q') or r.get('fit_accepted'))]
            row[key] = float(np.mean(numbers)) if numbers else None
            row[key+'_std'] = float(np.std(numbers, ddof=1)) if len(numbers) > 1 else None
        row['accepted'] = sum(bool(r.get('fit_accepted')) for r in rows)
        result.append(row)
    reference = result[0]['f0_hz'] if result else None
    for row in result:
        row['delta_f0_hz'] = row['f0_hz']-reference if reference is not None and row['f0_hz'] is not None else None
    return result


def comparison_trace(data, mode='raw', drive=1, baseline=()):
    """Compare on shared coverage only; average the reference in complex I/Q."""
    f, amp, phase = data['freqs'], data['R'], data['theta']
    if mode == 'normalized':
        return (f, amp/drive, phase) if drive else (f[:0], amp[:0], phase[:0])
    if mode == 'relative':
        if not baseline:
            return f[:0], amp[:0], phase[:0]
        low, high = max(b['freqs'][0] for b in baseline), min(b['freqs'][-1] for b in baseline)
        mask = (f >= low) & (f <= high)
        f, amp, phase = f[mask], amp[mask], phase[mask]
        ref = np.mean([np.interp(f, b['freqs'], b['X']) + 1j*np.interp(f, b['freqs'], b['Y'])
                       for b in baseline], axis=0)
        good = np.abs(ref) > np.finfo(float).eps
        amp = np.divide(amp, np.abs(ref), out=np.full(amp.shape, np.nan), where=good)
        phase = np.angle(np.exp(1j*np.deg2rad(phase))*np.conj(ref), deg=True)
        phase[~good] = np.nan
    return f, amp, phase


class ParameterSweepWorker(QThread):
    run_started = pyqtSignal(object)
    point = pyqtSignal(object)
    run_done = pyqtSignal(object)

    def __init__(self, controller, parameters, settings, directory):
        super().__init__()
        self.controller, self.parameters, self.settings = controller, parameters, settings
        self.frequencies = settings.validate().copy()
        self.runs = build_runs(settings, parameters)
        self.directory = Path(directory)
        self.stop_requested = False
        self.active_segment = None
        self.outcome = None
        self.created_at_utc = datetime.now(timezone.utc).isoformat()

    def stop(self):
        self.stop_requested = True
        if self.active_segment is not None:
            self.active_segment.stop()

    def _save(self, status, error=None):
        write_json(self.directory/'experiment.json', dict(version=2, status=status, error=error,
                   settings=asdict(self.settings), baseline_parameters=asdict(self.parameters),
                   reference_value=self.settings.condition_values()[0], created_at_utc=self.created_at_utc,
                   updated_at_utc=datetime.now(timezone.utc).isoformat(), runs=self.runs))
        temporary = self.directory/'summary.csv.tmp'
        with temporary.open('w', newline='', encoding='utf-8-sig') as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(self.runs)
        temporary.replace(self.directory/'summary.csv')
        statistics = summarize(self.runs, self.settings.condition_values())
        write_json(self.directory/'statistics.json', statistics)
        temporary = self.directory/'statistics.csv.tmp'
        with temporary.open('w', newline='', encoding='utf-8-sig') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(statistics[0]))
            writer.writeheader()
            writer.writerows(statistics)
        temporary.replace(self.directory/'statistics.csv')

    def _fit(self, row, data, folder):
        try:
            if len(data['freqs']) < 9 or np.ptp(data['R']) <= np.finfo(float).eps:
                raise ValueError("피크/유효 측정점 부족")
            fit = fit_complex_resonance(data['freqs'], data['X'], data['Y'], data['X_sem'], data['Y_sem'],
                    f0_guess=row['peak_hz'], f0_bounds=(float(data['freqs'][0]), float(data['freqs'][-1])),
                    cancel_check=lambda: self.stop_requested, max_nfev=500)
            quality = assess_fit_quality(data['freqs'], data['X'], data['Y'], fit)
            covered = (data['freqs'][0] <= fit.f0_hz-fit.linewidth_hz/2
                       and data['freqs'][-1] >= fit.f0_hz+fit.linewidth_hz/2)
            notes = list(quality.reasons)
            if not covered:
                notes.append("피팅 선폭의 양쪽 측정 범위 부족")
            row.update(f0_hz=fit.f0_hz, q=fit.q,
                       fit_accepted=bool(fit.success and quality.accepted and covered),
                       fit_notes='; '.join(notes))
            result = dict(fit=asdict(fit), quality=asdict(quality),
                          accepted=row['fit_accepted'], notes=notes)
        except InterruptedError:
            raise
        except Exception as exc:
            row.update(fit_accepted=False, fit_notes=str(exc))
            result = dict(accepted=False, error=str(exc))
        # File errors abort the experiment rather than becoming a fit failure.
        write_json(folder/'fit.json', result)

    def _measure(self, row):
        folder = self.directory/row['folder']
        folder.mkdir()
        params = replace(self.parameters, drive_amplitude_fraction=row['drive'],
                         frequency_hz=float(self.frequencies[0]),
                         minimum_frequency_hz=float(self.frequencies[0]),
                         maximum_frequency_hz=float(self.frequencies[-1]))
        write_json(folder/'settings.json', dict(parameters=asdict(params), condition=dict(row),
                   requested_frequencies_hz=self.frequencies,
                   condition_settle_s=self.settings.condition_settle_s))
        segment = SweepWorker(self.controller, params, self.frequencies.copy(), row['settle'],
                              row['samples'], condition_settle_s=self.settings.condition_settle_s)
        self.active_segment = segment
        if self.stop_requested:
            segment.stop()
        count = 0
        def on_point(*values):
            nonlocal count
            count += 1
            self.point.emit(dict(id=row['id'], count=count, total=len(self.frequencies), values=values))
        segment.point.connect(on_point, Qt.DirectConnection)
        started = time.monotonic()
        error = None
        data = {}
        try:
            segment.measure()
            if not self.stop_requested and len(segment.last_result.get('freqs', [])) != len(self.frequencies):
                raise RuntimeError("스윕이 요청한 포인트를 모두 수집하지 못했습니다.")
        except Exception as exc:
            error = str(exc)
            raise
        finally:
            self.active_segment = None
            data = segment.last_result
            row.update(status='failed' if error else 'stopped' if self.stop_requested else 'complete',
                       error=error, elapsed_s=time.monotonic()-started, points=len(data.get('freqs', [])),
                       finished_at_utc=datetime.now(timezone.utc).isoformat())
            applied = getattr(segment, 'applied_parameters', None)
            write_json(folder/'applied_settings.json', dict(
                parameters=asdict(applied) if applied is not None else None,
                backend=type(self.controller).__name__,
                preset='verified_channel_A_sweep' if isinstance(self.controller, FPGAController) else 'simulation'))
            if row['points']:
                np.savez_compressed(folder/'sweep.npz', **data)
                keys = ('freqs', 'R', 'theta', 'X', 'Y', 'X_sem', 'Y_sem', 'XY_cov', 'n_samples', 'requested_freqs')
                with (folder/'sweep.csv').open('w', newline='', encoding='utf-8-sig') as handle:
                    writer = csv.writer(handle)
                    writer.writerow(['Frequency_Hz', 'Amplitude_R_counts', 'Phase_deg', 'X_counts', 'Y_counts',
                                     'X_SEM_counts', 'Y_SEM_counts', 'XY_cov_counts2', 'N_samples', 'Requested_frequency_Hz'])
                    writer.writerows(zip(*(data[k] for k in keys)))
                save_diagnostics(folder/'sweep.csv', data)
                index = int(np.argmax(data['R']))
                row.update(peak_hz=float(data['freqs'][index]), max_amplitude=float(data['R'][index]),
                           mean_sem=float(np.mean(np.hypot(data['X_sem'], data['Y_sem']))),
                           min_samples=int(np.min(data['n_samples'])), max_samples=int(np.max(data['n_samples'])),
                           mean_acquisition_s=float(np.mean(data['acquisition_s'])) if 'acquisition_s' in data else None,
                           transport_flags=int(np.count_nonzero(np.asarray(data.get('diagnostic_flags', []), int) & 4)))
        if row['status'] == 'complete' and not self.stop_requested:
            self._fit(row, data, folder)
        return data

    def run(self):
        status, error, created = 'complete', None, False
        try:
            self.directory.mkdir(parents=True, exist_ok=False)
            created = True
            self._save('running')
            for row in self.runs:
                if self.stop_requested:
                    break
                row['status'] = 'running'
                row['started_at_utc'] = datetime.now(timezone.utc).isoformat()
                self._save('running')
                self.run_started.emit(dict(row))
                try:
                    data = self._measure(row)
                except InterruptedError:
                    row['status'] = 'stopped'
                    if not self.stop_requested:
                        raise
                    break
                except Exception as exc:
                    row.update(status='failed', error=str(exc))
                    raise
                if self.stop_requested:
                    row['status'] = 'stopped'
                self._save('running')
                self.run_done.emit(dict(record=dict(row), data=data))
            if self.stop_requested:
                status = 'stopped'
        except Exception as exc:
            status, error = 'failed', str(exc)
        finally:
            for name in ('stop_output', 'stop_stream'):
                try:
                    getattr(self.controller, name)()
                except Exception as exc:
                    status, error = 'failed', f"{error or ''} {name}: {exc}"
            if created:
                try:
                    self._save(status, error)
                except Exception as exc:
                    status, error = 'failed', f"{error or ''} 저장 실패: {exc}"
            self.outcome = dict(status=status, error=error, runs=self.runs, directory=str(self.directory))


def load_experiment(directory):
    directory = Path(directory)
    experiment = json.loads((directory/'experiment.json').read_text(encoding='utf-8'))
    if experiment.get('version') not in (1, 2):
        raise ValueError("지원하지 않는 실험 형식")
    traces = {}
    for row in experiment['runs']:
        name = row['folder']
        if not name or Path(name).name != name or '/' in name or '\\' in name or name in ('.', '..'):
            raise ValueError("잘못된 측정 폴더")
        path = directory/name/'sweep.npz'
        if not path.resolve().is_relative_to(directory.resolve()):
            raise ValueError("실험 폴더 외부 데이터")
        if path.exists():
            with np.load(path, allow_pickle=False) as arrays:
                traces[row['id']] = {key: arrays[key].copy() for key in arrays.files}
    return experiment, traces
