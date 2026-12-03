"""FPGA experiment configuration, progress and offline comparison."""
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
import math

import numpy as np
import pyqtgraph as pg
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel,
    QPushButton, QComboBox, QLineEdit, QDoubleSpinBox, QSpinBox, QCheckBox,
    QTableWidget, QTableWidgetItem, QAbstractItemView, QHeaderView, QTabWidget, QMessageBox)

from fpga_i18n import FileDialog as QFileDialog
from fpga_parameter_sweep import (ParameterSweepSettings, ParameterSweepWorker,
                                  VARIABLES, build_runs, load_experiment, summarize, comparison_trace)


def spin(low, high, value, decimals=3):
    field = QDoubleSpinBox()
    field.setDecimals(decimals)
    field.setRange(low, high)
    field.setValue(value)
    return field


def fill_table(table, rows):
    table.setRowCount(len(rows))
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            text = '' if value is None else f'{value:.6g}' if isinstance(value, float) else str(value)
            item = QTableWidgetItem(text)
            item.setToolTip(text)
            table.setItem(i, j, item)


def table(headers):
    widget = QTableWidget(0, len(headers))
    widget.setHorizontalHeaderLabels(headers)
    widget.setEditTriggers(QAbstractItemView.NoEditTriggers)
    widget.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
    widget.horizontalHeader().setStretchLastSection(True)
    return widget


def experiment_values(settings):
    if settings['variable'] == 'all':
        return list(range(1, math.prod(len(settings[k]) for k in
                    ('drive_values', 'settle_values', 'sample_values'))+1))
    return settings['values']


def condition_name(row, settings):
    if settings['variable'] == 'all':
        return f"D={row['drive']:g} FS; t={row['settle']:g} s; N={row['samples']}"
    return f"{row['value']:g}"


class ParameterSweepMixin:
    def _build_parameter_sweep(self):
        self.parameter_worker = None
        self.parameter_experiment = None
        self.parameter_traces = {}
        self.parameter_directory = None
        panel = QWidget()
        layout = QVBoxLayout(panel)
        grid = QGridLayout()
        self.parameter_variable = QComboBox()
        for key, label in VARIABLES.items():
            self.parameter_variable.addItem(label, key)
        self.parameter_variable.addItem('3개 변수 · 모든 조합', 'all')
        self.parameter_values = QLineEdit('0.3, 0.5, 0.7')
        self.parameter_values.setToolTip('쉼표 또는 공백으로 구분. 첫 값이 비교 기준입니다. 변수 변경 시 값 목록도 변경하세요.')
        self.parameter_low = spin(1, 6249999, 4700)
        self.parameter_high = spin(1, 6249999, 5100)
        self.parameter_step = spin(.003, 100000, 1)
        self.parameter_settle = spin(.05, 60, .1)
        self.parameter_samples = QSpinBox()
        self.parameter_samples.setRange(1, 100000)
        self.parameter_samples.setValue(512)
        self.parameter_repeats = QSpinBox()
        self.parameter_repeats.setRange(1, 100)
        self.parameter_repeats.setValue(1)
        self.parameter_wait = spin(0, 600, 1)
        self.parameter_random = QCheckBox('반복 묶음 내 무작위 순서')
        self.parameter_seed = QSpinBox()
        self.parameter_seed.setRange(0, 2147483647)
        fields = [('변경 변수', self.parameter_variable), ('조건값 (첫 값=기준)', self.parameter_values),
                  ('시작 Hz', self.parameter_low), ('끝 Hz', self.parameter_high),
                  ('간격 Hz', self.parameter_step), ('기준 정착 s', self.parameter_settle),
                  ('기준 샘플 수', self.parameter_samples), ('조건별 반복', self.parameter_repeats),
                  ('조건 적용 후 대기 s', self.parameter_wait), ('무작위 seed', self.parameter_seed)]
        for i, (label, field) in enumerate(fields):
            row, col = divmod(i, 5)
            title = QLabel(label)
            title.setWordWrap(True)
            grid.addWidget(title, row*2, col)
            grid.addWidget(field, row*2+1, col)
            grid.setColumnStretch(col, 1)
        layout.addLayout(grid)
        self.parameter_axes_panel = QWidget()
        axes_layout = QGridLayout(self.parameter_axes_panel)
        axes_layout.setContentsMargins(0, 0, 0, 0)
        self.parameter_axis_values = {}
        for i, (key, default) in enumerate((('drive', '0.3, 0.5, 0.7'),
                                            ('settle', '0.05, 0.1, 0.2'),
                                            ('samples', '128, 256, 512'))):
            axes_layout.addWidget(QLabel(VARIABLES[key]), 0, i)
            field = QLineEdit(default)
            self.parameter_axis_values[key] = field
            axes_layout.addWidget(field, 1, i)
            axes_layout.setColumnStretch(i, 1)
        layout.addWidget(self.parameter_axes_panel)
        self.parameter_variable.currentIndexChanged.connect(self._parameter_mode_changed)
        self._parameter_mode_changed()
        layout.addWidget(self.parameter_random)
        description = QLabel('조합 모드는 세 목록의 모든 조합을 측정합니다. 값이 하나인 변수는 고정됩니다. 주파수 배열은 동일하며 Drive는 0~1 FS입니다.')
        description.setWordWrap(True)
        layout.addWidget(description)
        buttons = QGridLayout()
        self.parameter_copy = QPushButton('현재 Sweeper 조건 가져오기')
        self.parameter_copy.clicked.connect(self._copy_parameter_settings)
        self.parameter_preview = QPushButton('실험 조건표 미리보기')
        self.parameter_preview.clicked.connect(self.preview_parameter_sweep)
        self.parameter_start = QPushButton('실험 시작 · 저장 위치 선택')
        self.parameter_start.clicked.connect(self.start_parameter_sweep)
        self.parameter_stop = QPushButton('실험 중지')
        self.parameter_stop.setEnabled(False)
        self.parameter_stop.clicked.connect(self.stop_parameter_sweep)
        self.parameter_open = QPushButton('저장 실험 열기')
        self.parameter_open.clicked.connect(self.open_parameter_experiment)
        for i, button in enumerate((self.parameter_copy, self.parameter_preview, self.parameter_start,
                                    self.parameter_stop, self.parameter_open)):
            buttons.addWidget(button, i//3, i%3)
        layout.addLayout(buttons)
        self.parameter_status = QLabel('준비 · 기준 Drive는 왼쪽 Drive 설정을 사용합니다.')
        self.parameter_status.setWordWrap(True)
        layout.addWidget(self.parameter_status)
        self.parameter_path = QLabel('')
        self.parameter_path.setWordWrap(True)
        layout.addWidget(self.parameter_path)
        self.parameter_table = table(['순서', '변수값', '반복', 'Drive FS', '정착 s', '샘플',
                                      '상태', '수집 점', '시간 s', 'f0 Hz', 'Q', 'Fit 통과', '비고'])
        self.parameter_table.setMaximumHeight(180)
        layout.addWidget(self.parameter_table)
        options = QHBoxLayout()
        self.parameter_display = QComboBox()
        self.parameter_display.addItem('원래 진폭·위상', 'raw')
        self.parameter_display.addItem('진폭 / Drive (0 FS 제외)', 'normalized')
        self.parameter_display.addItem('기준 평균 대비 진폭비·위상차', 'relative')
        self.parameter_display.currentIndexChanged.connect(self._draw_parameter_results)
        self.parameter_metric = QComboBox()
        for key, label in [('f0_hz', 'f0 (Hz)'), ('q', 'Q'), ('max_amplitude', '최대 진폭 (counts)'),
                           ('elapsed_s', '측정 시간 (s)'), ('mean_sem', '평균 복소 SEM (counts)')]:
            self.parameter_metric.addItem(label, key)
        self.parameter_metric.currentIndexChanged.connect(self._draw_parameter_results)
        options.addWidget(QLabel('곡선 표시'))
        options.addWidget(self.parameter_display)
        options.addWidget(QLabel('변수별 추세'))
        options.addWidget(self.parameter_metric)
        layout.addLayout(options)
        axis_options = QHBoxLayout()
        axis_options.addWidget(QLabel('추세 X축 · 다른 두 변수는 별도 곡선'))
        self.parameter_trend_axis = QComboBox()
        for key, label in VARIABLES.items():
            self.parameter_trend_axis.addItem(label, key)
        self.parameter_trend_axis.currentIndexChanged.connect(self._draw_parameter_results)
        axis_options.addWidget(self.parameter_trend_axis)
        layout.addLayout(axis_options)
        filters = QHBoxLayout()
        filters.addWidget(QLabel('비교 조건 필터'))
        self.parameter_filters = {}
        for key, label in VARIABLES.items():
            filters.addWidget(QLabel(label))
            combo = QComboBox()
            combo.addItem('All', None)
            combo.currentIndexChanged.connect(self._draw_parameter_results)
            self.parameter_filters[key] = combo
            filters.addWidget(combo)
        layout.addLayout(filters)
        results = QTabWidget()
        curves = QWidget()
        curve_layout = QVBoxLayout(curves)
        self.parameter_amp = pg.PlotWidget()
        self.parameter_amp.addLegend().setColumnCount(2)
        self.parameter_phase = pg.PlotWidget()
        self.parameter_phase.setXLink(self.parameter_amp)
        for plot in (self.parameter_amp, self.parameter_phase):
            plot.setLabel('bottom', 'Frequency', units='Hz')
            curve_layout.addWidget(plot)
        results.addTab(curves, '조건별 곡선 비교')
        statistics = QWidget()
        stat_layout = QVBoxLayout(statistics)
        self.parameter_summary = table(['변수값', '완료/통과', '최대 진폭 평균±SD',
            '시간 평균±SD (s)', 'f0 평균±SD (Hz)', 'Q 평균±SD', 'SEM 평균±SD', '기준 대비 Δf0 Hz'])
        self.parameter_summary.setMaximumHeight(180)
        stat_layout.addWidget(self.parameter_summary)
        hint = QLabel('점: 개별 반복 / 선·오차막대: 평균·표본 표준편차. f0/Q는 Fit 통과 결과만 포함.')
        hint.setWordWrap(True)
        stat_layout.addWidget(hint)
        self.parameter_trend = pg.PlotWidget()
        self.parameter_trend.addLegend()
        stat_layout.addWidget(self.parameter_trend)
        results.addTab(statistics, '반복 통계·추세')
        layout.addWidget(results, 1)
        self.parameter_tab_index = self.tabs.addTab(panel, '⑦ Parameter Sweep')
        self._parameter_live = []
        self._parameter_live_curves = None

    def _parameter_mode_changed(self):
        combined = self.parameter_variable.currentData() == 'all'
        self.parameter_axes_panel.setVisible(combined)
        self.parameter_values.setEnabled(not combined)
        self.parameter_settle.setEnabled(not combined)
        self.parameter_samples.setEnabled(not combined)

    def _configure_parameter_filters(self):
        runs = self.parameter_experiment['runs']
        for key, combo in self.parameter_filters.items():
            combo.blockSignals(True)
            combo.clear()
            combo.addItem('All', None)
            for value in sorted(set(r[key] for r in runs)):
                combo.addItem(f'{value:g}', value)
            combo.blockSignals(False)

    def _parameter_busy(self):
        worker = getattr(self, 'parameter_worker', None)
        return worker is not None and worker.isRunning()

    def _auto_busy(self):
        return self._parameter_busy() or super()._auto_busy()

    def _copy_parameter_settings(self):
        self.parameter_low.setValue(self.f_start_spin.value())
        self.parameter_high.setValue(self.f_stop_spin.value())
        self.parameter_step.setValue((self.f_stop_spin.value()-self.f_start_spin.value()) /
                                      max(1, self.n_points_spin.value()-1))
        self.parameter_settle.setValue(max(.05, self.sweep_min_settle_spin.value()))
        self.parameter_samples.setValue(self.sweep_samples_spin.value())

    def _parameter_configuration(self):
        def parse(field):
            return tuple(float(v) for v in field.text().replace(',', ' ').split())
        combined = self.parameter_variable.currentData() == 'all'
        values = () if combined else parse(self.parameter_values)
        axes = dict(drive_values=parse(self.parameter_axis_values['drive']),
                    settle_values=parse(self.parameter_axis_values['settle']),
                    sample_values=parse(self.parameter_axis_values['samples'])) if combined else {}
        settings = ParameterSweepSettings(variable=self.parameter_variable.currentData(), values=values,
            low_hz=self.parameter_low.value(), high_hz=self.parameter_high.value(),
            step_hz=self.parameter_step.value(), settle_s=self.parameter_settle.value(),
            samples=self.parameter_samples.value(), repeats=self.parameter_repeats.value(),
            randomize=self.parameter_random.isChecked(), seed=self.parameter_seed.value(),
            condition_settle_s=self.parameter_wait.value(), **axes)
        settings.validate()
        params = self._fpga_parameters(fixed=True, minimum=settings.low_hz, maximum=settings.high_hz)
        return settings, params

    def preview_parameter_sweep(self):
        if self._parameter_busy():
            return
        try:
            settings, params = self._parameter_configuration()
            runs = build_runs(settings, params)
            self.parameter_experiment = None
            self.parameter_traces = {}
            self.parameter_directory = None
            self.parameter_path.clear()
            for plot in (self.parameter_amp, self.parameter_phase, self.parameter_trend):
                plot.clear()
            self.parameter_summary.setRowCount(0)
            self._fill_parameter_table(runs)
            n = len(settings.validate())
            minimum = sum(n*r['settle']+settings.condition_settle_s for r in runs)
            self.parameter_status.setText(f'{len(runs)}회 × {n:,}점 · 정착 대기만 최소 {minimum:.1f}s + 수집·통신·피팅 시간 · '
                                          f'기준값 {condition_name(next(r for r in runs if r["value"] == settings.condition_values()[0]), asdict(settings))}')
        except Exception as exc:
            QMessageBox.warning(self, '실험 조건', str(exc))

    def start_parameter_sweep(self, checked=False, *, directory=None):
        if self._pressure_feedback_busy():
            QMessageBox.warning(self, "차압 자동 유지", "차압 자동 유지를 해제한 뒤 Parameter Sweep을 시작하세요.")
            return
        if self._parameter_busy():
            return
        try:
            if self.fpga is None:
                raise ValueError('FPGA 연결이 필요합니다.')
            if self._auto_busy():
                raise ValueError('진행 중인 자동 스윕/공진 탐색이 끝난 뒤 실행하세요.')
            for name in ('sweep_worker', 'fpga_error_worker', 'fpga_delay_worker',
                         'fpga_response_worker', 'fpga_peak_worker', 'fpga_initial_worker'):
                worker = getattr(self, name, None)
                if worker is not None and worker.isRunning():
                    raise ValueError('진행 중인 FPGA 측정이 끝난 뒤 실행하세요.')
            settings, params = self._parameter_configuration()
            if directory is None:
                parent = QFileDialog.getExistingDirectory(self, 'Parameter Sweep 저장 위치', str(Path.cwd()))
                if not parent:
                    return
                directory = Path(parent)/datetime.now().strftime('parameter_sweep_%Y%m%d_%H%M%S_%f')
            if Path(directory).exists():
                raise ValueError('기존 폴더를 덮어쓸 수 없습니다. 새 폴더가 필요합니다.')
            if self.plotter_worker and self.plotter_worker.isRunning():
                self.stop_plotter()
                if self.plotter_worker and self.plotter_worker.isRunning():
                    raise ValueError('Plotter 종료 후 다시 실행하세요.')
            if self.pll_enable_btn.isChecked():
                self.pll_enable_btn.setChecked(False)
            worker = ParameterSweepWorker(self.fpga, params, settings, directory)
            self.parameter_worker = self.sweep_worker = worker
            self.parameter_directory = Path(directory)
            self.parameter_experiment = dict(settings=asdict(settings), runs=[dict(r) for r in worker.runs])
            self._configure_parameter_filters()
            self.parameter_traces = {}
            self.parameter_path.setText(str(directory))
            self.parameter_display.setCurrentIndex(0)
            self._fill_parameter_table(worker.runs)
            self._draw_parameter_results()
            worker.run_started.connect(self._parameter_run_started)
            worker.point.connect(self._parameter_point)
            worker.run_done.connect(self._parameter_run_done)
            worker.finished.connect(self._parameter_finished)
            self._lock_auto_controls(True)
            self.auto_stop_btn.setEnabled(False)
            self.parameter_stop.setEnabled(True)
            self.tabs.setCurrentIndex(self.parameter_tab_index)
            worker.start()
        except Exception as exc:
            QMessageBox.warning(self, 'Parameter Sweep 시작 실패', str(exc))

    def stop_parameter_sweep(self):
        if self.parameter_worker:
            self.parameter_worker.stop()
            self.parameter_status.setText('중지 요청 · 부분 데이터 저장 및 출력 정지 중')

    def _parameter_run_started(self, row):
        self._set_auto_drive_indicator(True)
        self._parameter_live = []
        self._parameter_live_curves = None
        self.parameter_experiment['runs'][row['id']-1] = row
        self._fill_parameter_table(self.parameter_experiment['runs'])
        self._draw_parameter_results()
        label = condition_name(row, self.parameter_experiment['settings'])
        self.parameter_status.setText(f"{row['id']}/{len(self.parameter_experiment['runs'])}회 · 값 {label} · 반복 {row['repeat']}")

    def _parameter_point(self, point):
        self._parameter_live.append(point['values'])
        if point['count'] % 5 and point['count'] != point['total']:
            return
        if self._parameter_live_curves is None:
            self._parameter_live_curves = (self.parameter_amp.plot(pen=pg.mkPen('#e66101', width=2), name='현재 측정'),
                                           self.parameter_phase.plot(pen=pg.mkPen('#e66101', width=2)))
        values = np.asarray(self._parameter_live)
        self._parameter_live_curves[0].setData(values[:, 0], values[:, 1])
        self._parameter_live_curves[1].setData(values[:, 0], values[:, 2])
        self.parameter_status.setText(f"{point['id']}/{len(self.parameter_experiment['runs'])}회 · {point['count']:,}/{point['total']:,}점")

    def _parameter_run_done(self, result):
        row = result['record']
        self.parameter_experiment['runs'][row['id']-1] = row
        self.parameter_traces[row['id']] = result['data']
        self._parameter_live_curves = None
        self._set_auto_drive_indicator(False)
        self._fill_parameter_table(self.parameter_experiment['runs'])
        self._draw_parameter_results()

    def _parameter_finished(self):
        outcome = self.parameter_worker.outcome
        self._lock_auto_controls(False)
        self.parameter_stop.setEnabled(False)
        self._set_auto_drive_indicator(False)
        self._parameter_live_curves = None
        self.parameter_experiment['runs'] = outcome['runs']
        # Reload also includes a partial trace saved after a stop or transport error.
        try:
            self.parameter_experiment, self.parameter_traces = load_experiment(self.parameter_directory)
        except Exception:
            pass
        self.parameter_experiment.update(runs=outcome['runs'], status=outcome['status'])
        self._fill_parameter_table(outcome['runs'])
        self._draw_parameter_results()
        accepted = sum(bool(r.get('fit_accepted')) for r in outcome['runs'])
        self.parameter_status.setText(f"{outcome['status']} · Fit 통과 {accepted}/{len(outcome['runs'])}" +
                                       (f" · {outcome['error']}" if outcome['error'] else ''))

    def _fill_parameter_table(self, runs):
        def notes(row):
            parts = [str(row[k]) for k in ('error', 'fit_notes') if row.get(k)]
            if row.get('transport_flags'):
                parts.append(f"Transport flags: {row['transport_flags']} points")
            if row.get('min_samples') is not None:
                parts.append(f"Actual samples: {row['min_samples']}~{row['max_samples']}")
            return '; '.join(parts)
        fill_table(self.parameter_table, [[r.get(k) for k in ('id', 'value', 'repeat', 'drive', 'settle',
            'samples', 'status', 'points', 'elapsed_s', 'f0_hz', 'q', 'fit_accepted')] +
            [notes(r)] for r in runs])

    def _draw_parameter_results(self):
        if not self.parameter_experiment:
            return
        for plot in (self.parameter_amp, self.parameter_phase, self.parameter_trend):
            plot.clear()
        self._parameter_live_curves = None
        settings, runs = self.parameter_experiment['settings'], self.parameter_experiment['runs']
        values = experiment_values(settings)
        reference = next(r for r in runs if r['value'] == values[0])
        reference_name = condition_name(reference, settings)
        def matches_filter(row):
            return all(combo.currentData() is None or row[key] == combo.currentData()
                       for key, combo in self.parameter_filters.items())
        visible_runs = [r for r in runs if matches_filter(r)]
        mode = self.parameter_display.currentData()
        self.parameter_amp.setLabel('left', {'raw': 'Amplitude (counts)', 'normalized': 'Amplitude / Drive (counts/FS)',
                                             'relative': 'Amplitude / reference'}[mode])
        self.parameter_phase.setLabel('left', 'Phase difference' if mode == 'relative' else 'Phase', units='deg')
        baseline = [self.parameter_traces[r['id']] for r in runs if r['value'] == values[0]
                    and r['status'] == 'complete' and r['id'] in self.parameter_traces]
        for row in visible_runs:
            data = self.parameter_traces.get(row['id'])
            if data is None or not len(data.get('freqs', [])):
                continue
            f, amp, phase = comparison_trace(data, mode, row['drive'], baseline)
            if not len(f):
                continue
            color = pg.intColor(values.index(row['value']), hues=max(3, len(values)))
            name = f"{condition_name(row, settings)} / R{row['repeat']} [{row['status']}]"
            self.parameter_amp.plot(f, amp, pen=pg.mkPen(color, width=1.5), name=name)
            self.parameter_phase.plot(f, phase, pen=pg.mkPen(color, width=1.5))
        if mode == 'relative' and not baseline:
            self.parameter_amp.setTitle('기준값의 완료된 측정이 필요합니다.')
        else:
            self.parameter_amp.setTitle(f"기준값: {reference_name}" if mode == 'relative' else '')
        stats = [r for r in summarize(runs, values) if matches_filter(r)]
        def mean_sd(row, key):
            if row[key] is None:
                return ''
            sd = row[key+'_std']
            return f"{row[key]:.6g}" + (f" ± {sd:.3g}" if sd is not None else ' (1회)')
        fill_table(self.parameter_summary, [[condition_name(r, settings), f"{r['completed']}/{r['accepted']}"] +
                    [mean_sd(r, k) for k in ('max_amplitude', 'elapsed_s', 'f0_hz', 'q', 'mean_sem')] +
                    [r['delta_f0_hz']] for r in stats])
        metric = self.parameter_metric.currentData()
        self.parameter_trend.setLabel('left', self.parameter_metric.currentText())
        axis = self.parameter_trend_axis.currentData() if settings['variable'] == 'all' else settings['variable']
        self.parameter_trend.setLabel('bottom', VARIABLES[axis])
        eligible = [r for r in visible_runs if r['status'] == 'complete' and r.get(metric) is not None
                    and (metric not in ('f0_hz', 'q') or r.get('fit_accepted'))]
        others = [k for k in VARIABLES if k != axis] if settings['variable'] == 'all' else []
        groups = list(dict.fromkeys(tuple(r[k] for k in others) for r in visible_runs))
        for index, group in enumerate(groups):
            matches = lambda row: tuple(row[k] for k in others) == group
            rows = [r for r in eligible if matches(r)]
            color = pg.intColor(index, hues=max(3, len(groups)))
            self.parameter_trend.plot([r[axis] for r in rows], [r[metric] for r in rows],
                                      pen=None, symbol='o', symbolSize=6, symbolBrush=color)
            means = sorted((r for r in stats if r[metric] is not None and matches(r)), key=lambda r: r[axis])
            if means:
                x, y = np.array([r[axis] for r in means]), np.array([r[metric] for r in means])
                label = '; '.join(f'{key}={value:g}' for key, value in zip(others, group)) or VARIABLES[axis]
                self.parameter_trend.plot(x, y, pen=pg.mkPen(color, width=2), symbol='s', name=label)
                sd = np.array([r[metric+'_std'] or 0 for r in means])
                self.parameter_trend.addItem(pg.ErrorBarItem(x=x, y=y, top=sd, bottom=sd, pen=color))

    def open_parameter_experiment(self, checked=False, *, directory=None):
        if self._parameter_busy():
            return
        directory = directory or QFileDialog.getExistingDirectory(self, '저장된 Parameter Sweep 열기')
        if not directory:
            return
        try:
            experiment, traces = load_experiment(directory)
            self.parameter_experiment, self.parameter_traces = experiment, traces
            self._configure_parameter_filters()
            self.parameter_directory = Path(directory)
            self.parameter_path.setText(str(directory))
            self._fill_parameter_table(experiment['runs'])
            self._draw_parameter_results()
            first = experiment_values(experiment['settings'])[0]
            reference = next(r for r in experiment['runs'] if r['value'] == first)
            self.parameter_status.setText(f"저장 실험 · {experiment['status']} · 기준값 {condition_name(reference, experiment['settings'])}")
            self.tabs.setCurrentIndex(self.parameter_tab_index)
        except Exception as exc:
            QMessageBox.warning(self, '실험 열기 실패', str(exc))
