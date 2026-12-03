"""GUI ownership of the bounded closed-loop delay optimization."""
from collections import deque

from PyQt5.QtWidgets import QCheckBox, QDoubleSpinBox, QLabel, QPushButton, QMessageBox, QWidget, QGridLayout
from fpga_pll_refinement import ClosedLoopDelayWorker
from fpga_pll_tracking_check import PLLTrackingCheckWorker
from pll_validation import PLLValidationSettings, stability_reason_text
from collapsible_section import CollapsibleSection, fold_grid_rows
import pyqtgraph as pg
import numpy as np
from fpga_initial_resonance import InitialResonanceWorker,verification_bounds


class RefinementMixin:
    def _build_refinement_controls(self, group):
        self.fpga_peak_worker = None
        self.fpga_initial_worker=None
        self.fpga_tracking_check_worker = None
        self._tracking_check_locked = []
        self._tracking_check_requested = False
        self._request_tracking_check_once = False
        self._request_zero_recording_once = False
        self._zero_recording_requested = False
        self._zero_tracking_evidence = None
        self._initial_outcome=None
        self._pll_start_validated=False
        self._pll_validation_failed=False
        self._initial_locked=[]
        self._peak_outcome = None
        self._peak_locked = []
        self._last_peak_refinement = None
        layout = group.layout()
        row = layout.rowCount()
        first_row = row
        self.fpga_peak_auto_check = QCheckBox("error 영점 보정 후 폐루프 진폭 최대점 확인")
        self.fpga_peak_auto_check.setChecked(True)
        self.fpga_peak_auto_check.setToolTip("PLL 시작 시 AGC 해제 후 진폭 안정화를 확인하고 주변 delay 탐색. 완료 후 AGC 원래 상태 복구.")
        self.fpga_auto_delay_check.setToolTip("PLL 시작 시 초기 공진 스윕 후 반드시 수행합니다. 수동 error 보정은 별도로 실행할 수 있습니다.")
        layout.addWidget(self.fpga_peak_auto_check,row,0,1,2)
        layout.addWidget(QLabel("폐루프 delay 탐색 반폭 (turn):"),row+1,0)
        self.fpga_peak_width_spin = QDoubleSpinBox()
        self.fpga_peak_width_spin.setDecimals(6)
        self.fpga_peak_width_spin.setRange(1/2048,1/32)
        self.fpga_peak_width_spin.setValue(1/128)
        layout.addWidget(self.fpga_peak_width_spin,row+1,1)
        self.fpga_peak_btn = QPushButton("폐루프 delay · 진폭 최대점 지금 확인")
        self.fpga_peak_btn.clicked.connect(self.start_fpga_peak_refinement)
        layout.addWidget(self.fpga_peak_btn,row+2,0,1,2)
        self.fpga_peak_label = QLabel("폐루프 진폭 최대점: 미확인")
        self.fpga_peak_label.setWordWrap(True)
        layout.addWidget(self.fpga_peak_label,row+3,0,1,2)
        startup_note=QLabel("PLL 활성화는 위에서 선택한 기준으로 시작합니다. 아래 버튼으로 영점 기준을 바로 실행할 수도 있습니다.")
        startup_note.setWordWrap(True)
        layout.addWidget(startup_note,row+4,0,1,2)
        self.tracking_check_btn = QPushButton("영점 기준 PLL 추적 확인 (기록 없음)")
        self.tracking_check_btn.setToolTip(
            "공진과 error 영점을 검증한 뒤 Plotter 탭에서 주파수를 관찰합니다. 진폭 최대점 검증과 기록은 수행하지 않습니다.")
        self.tracking_check_btn.clicked.connect(self._request_tracking_check)
        layout.addWidget(self.tracking_check_btn,row+5,0,1,2)
        self.zero_recording_btn = QPushButton("영점 기준 PLL 실험 시작 (최대점 미검증)")
        self.zero_recording_btn.setToolTip(
            "공진·error 영점·안정 추적을 검증한 뒤 기록합니다. 진폭 최대점 미검증으로 저장합니다.")
        self.zero_recording_btn.clicked.connect(self._request_zero_recording)
        layout.addWidget(self.zero_recording_btn,row+6,0,1,2)
        fold_grid_rows(layout, first_row, row+1, "진폭 최대점 탐색 설정")
        self._build_validation_controls(layout)

    def _build_validation_controls(self, layout):
        panel = QWidget()
        grid = QGridLayout(panel)
        self.validation_fields = {}
        defaults = PLLValidationSettings()
        specs = (
            ("timeout_s", "안정화 대기 제한 (s)", 5, 600, 1, 1.),
            ("window_s", "최소 관측 시간 (s)", 1, 60, 1, 1.),
            ("range_limit_fraction", "허용 진폭 변동폭 (%)", .001, 10, 3, 100.),
            ("projected_drift_limit_fraction", "허용 예상 드리프트 (%)", .001, 20, 3, 100.),
            ("scan_drift_limit_fraction", "탐색 전후 허용 진폭 변화 (%)", .001, 20, 3, 100.),
            ("search_timeout_s", "전체 탐색 제한 (s)", 30, 3600, 1, 1.))
        self._validation_scales = {}
        tips = {
            "timeout_s": "안정적인 진폭 관측을 기다리는 시간. 각 재측정에 적용합니다.",
            "window_s": "최소 관측 시간과 관측값 5개를 모두 확보합니다. 느린 수집에서는 구간이 자동 확장됩니다.",
            "range_limit_fraction": "관측 진폭의 (최대−최소)/중앙값 × 100",
            "projected_drift_limit_fraction": "관측 진폭의 상대 기울기 × 예상 탐색 시간 × 100",
            "scan_drift_limit_fraction": "같은 delay에서 탐색 전후 측정한 진폭 변화율의 절댓값",
            "search_timeout_s": "안정화 대기·재측정·범위 확장을 포함한 전체 제한. 안정화 제한보다 커야 합니다."}
        for row, (key, title, low, high, decimals, scale) in enumerate(specs):
            field = QDoubleSpinBox()
            field.setDecimals(decimals)
            field.setRange(low, high)
            field.setValue(getattr(defaults, key)*scale)
            field.setToolTip(tips[key])
            self.validation_fields[key] = field
            self._validation_scales[key] = scale
            grid.addWidget(QLabel(title), row, 0)
            grid.addWidget(field, row, 1)
        self.validation_reset_btn = QPushButton("검증 기준 기본값 복원")
        self.validation_reset_btn.clicked.connect(self._reset_validation_settings)
        grid.addWidget(self.validation_reset_btn, len(specs), 0, 1, 2)
        note = QLabel("설정은 다음 검증부터 적용합니다. 허용치를 높이면 통과 범위가 넓어집니다. 적용한 기준은 진단·측정 기록에 저장됩니다. 최대점 식별 기준은 별도로 유지합니다.")
        note.setWordWrap(True)
        grid.addWidget(note, len(specs)+1, 0, 1, 2)
        layout.addWidget(CollapsibleSection("PLL 검증 상세 설정", panel), layout.rowCount(), 0, 1, 2)
        diagnostics = QWidget()
        diag_layout = QGridLayout(diagnostics)
        self.validation_status = QLabel("검증 관측: 아직 실행하지 않았습니다.")
        self.validation_status.setWordWrap(True)
        diag_layout.addWidget(self.validation_status, 0, 0)
        self.validation_peak_plot = pg.PlotWidget()
        self.validation_peak_plot.setMinimumHeight(220)
        self.validation_peak_plot.setBackground("w")
        self.validation_peak_plot.setLabel("bottom", "Delay offset", units="turn")
        self.validation_peak_plot.setLabel("left", "Amplitude", units="counts")
        self.validation_peak_plot.addLegend()
        diag_layout.addWidget(self.validation_peak_plot, 1, 0)
        self.validation_peak_detail = QLabel("곡선: 측정 진폭 · 오차막대: 반복 변동 · 원: 최대 후보 · 별: 선택점")
        self.validation_peak_detail.setWordWrap(True)
        diag_layout.addWidget(self.validation_peak_detail, 2, 0)
        layout.addWidget(CollapsibleSection("PLL 검증 진단 · 진폭 탐색 곡선", diagnostics), layout.rowCount(), 0, 1, 2)

    def _validation_settings(self, *, validate=True):
        policy = PLLValidationSettings(**{key: field.value()/self._validation_scales[key]
                                        for key, field in self.validation_fields.items()})
        if validate:
            policy.validate()
        return policy

    def _validation_settings_widgets(self):
        return {"pll_validation_"+key:field for key,field in self.validation_fields.items()}

    def _restore_validation_settings(self, values):
        # Older experiments did not store a policy and used the original defaults.
        defaults = PLLValidationSettings().to_dict()
        defaults.update(values)
        policy = PLLValidationSettings(**defaults)
        policy.validate()
        for key, field in self.validation_fields.items():
            field.setValue(getattr(policy,key)*self._validation_scales[key])

    def _reset_validation_settings(self):
        defaults = PLLValidationSettings()
        for key, field in self.validation_fields.items():
            field.setValue(getattr(defaults,key)*self._validation_scales[key])

    def _show_validation_diagnostic(self, report):
        if report["kind"] == "stability":
            if report["metrics_computed"]:
                text = (f"진폭 변동 {report['range_fraction']:.3%} / {report['range_limit_fraction']:.3%}; "
                        f"예상 drift {report['projected_drift_fraction']:.3%} / {report['projected_drift_limit_fraction']:.3%}")
            else:
                text = f"관측값 {report['observation_count']}/{report['minimum_observations']}개 — 판정 대기"
            self.validation_status.setText(text + f" · 관측 {report['observed_window_s']:.1f} s · {stability_reason_text(report['reason'])}")
        elif report["kind"] == "peak_scan":
            plot = self.validation_peak_plot
            plot.clear()
            rows = sorted(report["rows"], key=lambda r:r["offset_turns"])
            x = np.array([r["offset_turns"] for r in rows])
            y = np.array([r["amplitude_counts"] for r in rows])
            u = np.array([r["amplitude_uncertainty_counts"] for r in rows])
            plot.plot(x,y,pen="b",symbol="o",name="Measured amplitude")
            plot.addItem(pg.ErrorBarItem(x=x,y=y,top=u,bottom=u,pen=pg.mkPen("b")))
            ids = [i for group in report["geometry"]["groups"] for i in group]
            plot.plot(x[ids],y[ids],pen=None,symbol="o",symbolSize=12,symbolBrush=None,
                      symbolPen="r",name="Peak candidates")
            contrast = float(y.max()-max(y[0],y[-1]))
            required = report["geometry"]["required_contrast_counts"]
            self.validation_peak_detail.setText(f"재측정 {report['measurement_round']}회 · 최대점−경계 차이 {contrast:.2f} counts; "
                                                f"필요 > {required:.2f} counts · 오차막대는 반복 변동(신뢰구간 아님)")
        elif report["kind"] == "selected_peak":
            peak = report["peak"]
            self.validation_peak_plot.plot([peak["offset_turns"]],[peak["amplitude_counts"]],
                                            pen=None,symbol="star",symbolSize=18,symbolBrush="g",name="Verified peak")
        elif report["kind"] == "peak_verification":
            check = report["report"]
            self.validation_status.setText("최대점 교차 검증 통과" if check["accepted"] else "최대점 교차 검증 실패")
            contrasts = "; ".join(
                f"{c['side']}: {c['contrast_counts']:.2f} / >{c['required_contrast_counts']:.2f} counts"
                for c in check["comparisons"])
            self.validation_peak_detail.setText("교차 측정 차이 / 필요 차이 · " + contrasts +
                f" · reference span={check['reference_span_counts']:.2f} / "
                f"{check['reference_span_limit_counts']:.2f} counts; "
                f"nonlinearity={check['reference_nonlinearity_counts']:.2f} counts")


    def _auto_busy(self):
        worker = getattr(self,"fpga_peak_worker",None)
        initial=getattr(self,"fpga_initial_worker",None)
        return (getattr(self,"fpga_tracking_check_worker",None) is not None or
                bool(worker and worker.isRunning()) or bool(initial and initial.isRunning()) or super()._auto_busy())

    def _request_zero_recording(self):
        self._request_tracking_check(record=True)

    def _request_tracking_check(self, checked=False, *, record=False):
        if self.pll_enable_btn.isChecked() or self._auto_busy() or self.fpga is None:
            return
        self._request_tracking_check_once = True
        self._request_zero_recording_once = record
        try:
            self.pll_enable_btn.setChecked(True)
        finally:
            self._request_tracking_check_once = False
            self._request_zero_recording_once = False

    def _start_tracking_check(self, parameters):
        self._tracking_check_samples = deque(maxlen=1200)
        self._tracking_check_error = None
        self.plotter_freq_curve.setData([], [])
        self.plotter_r_curve.setData([], [])
        self.plotter_freq_curve.setVisible(True)
        self.plotter_plot.enableAutoRange(axis="y", enable=True)
        self.tabs.setCurrentIndex(2)
        self.pll_locked_label.setText("영점 기준 주파수 추적 검증 중…")
        self.fpga_peak_label.setText("진폭 최대점 미검증 · 영점 기준 실험" if self._zero_recording_requested
                                    else "진폭 최대점 미검증 · 주파수 관찰 전용")
        worker = PLLTrackingCheckWorker(self.fpga, parameters)
        worker.stop_after_ready = self._zero_recording_requested
        worker.setParent(self)
        worker.observation.connect(self._draw_tracking_check)
        worker.failed.connect(self._tracking_check_failed)
        worker.finished.connect(self._tracking_check_finished)
        self.fpga_tracking_check_worker = worker
        widgets = set(self._settings_widgets().values()) | set(self.findChildren(QPushButton))
        self._tracking_check_locked = [(w,w.isEnabled()) for w in widgets
            if w is not self.pll_enable_btn and w.objectName() != "emergency_stop"]
        for widget,_ in self._tracking_check_locked:
            widget.setEnabled(False)
        worker.start()

    def _draw_tracking_check(self, sample):
        worker = self.sender()
        if worker is not self.fpga_tracking_check_worker or worker.stopped:
            return
        t, center, jitter = sample
        self._tracking_check_samples.append((t,center))
        horizon = self.plotter_window_spin.value()
        recent = [(x,y) for x,y in self._tracking_check_samples if x >= t-horizon]
        x,y = zip(*recent)
        self.plotter_freq_curve.setData(x,y)
        self.plotter_plot.setXRange(max(0.,t-horizon),max(horizon,t),padding=0)
        self.pll_locked_label.setText(
            f"영점 기준 주파수 관찰 · {center:,.3f} Hz · jitter {jitter:.3g} Hz · 최대점 미검증")

    def _tracking_check_failed(self, message):
        if self.sender() is self.fpga_tracking_check_worker:
            self._tracking_check_error = message

    def _tracking_check_finished(self):
        self._finish_tracking_check(self.sender())

    def _finish_tracking_check(self, worker):
        if worker is None or worker is not self.fpga_tracking_check_worker:
            return
        self.fpga_tracking_check_worker = None
        for widget,enabled in self._tracking_check_locked:
            widget.setEnabled(enabled)
        self._tracking_check_locked = []
        if not worker.stopped and self.pll_enable_btn.isChecked():
            if self._zero_recording_requested and not self._tracking_check_error and worker.ready_sample is not None:
                elapsed, center, jitter = worker.ready_sample
                self._zero_tracking_evidence = dict(elapsed_s=elapsed, center_hz=center, jitter_hz=jitter,
                                                    host_delivery_rate_hz=worker.ready_rate_hz)
                self._tracking_check_requested = False
                self._pll_validation_failed = False
                try:
                    self.plotter_record_check.setChecked(True)
                    self.start_plotter()
                    if self.plotter_worker is None:
                        raise RuntimeError("영점 기준 기록을 시작하지 못했습니다.")
                    self._update_fpga_pll_status()
                except Exception as exc:
                    if self.plotter_worker is not None:
                        self.stop_plotter()
                    self._abort_pll_start(str(exc))
            else:
                self._abort_pll_start(self._tracking_check_error or "영점 기준 주파수 관찰 종료")
        worker.deleteLater()

    def _reset_pll_verification_display(self):
        self._pll_start_validated=False
        self._pll_validation_failed=True
        self._last_peak_refinement=None
        self._last_delay_calibration=None
        self._last_step_response=None
        self._last_step_response_context=None
        self.fpga_step_response_label.setText("실측 폐루프 BW: 아직 측정하지 않았습니다.")
        self.fpga_step_response_label.setToolTip("")
        self.fpga_peak_label.setText("폐루프 진폭 최대점: 이번 검증 대기")
        self.fpga_peak_label.setToolTip("")
        self.pll_locked_label.setText("PLL: 이번 검증 대기")
        self.pll_locked_label.setToolTip("")

    def start_pll_preflight(self):
        if self._auto_busy() or not self.fpga:
            return False
        for name in ("sweep_worker","fpga_delay_worker","fpga_error_worker","fpga_response_worker"):
            worker=getattr(self,name,None)
            if worker and worker.isRunning(): return False
        if self.pingpong_active or self.baseline_active:
            return False
        if self.plotter_worker and self.plotter_worker.isRunning(): self.stop_plotter()
        self._reset_pll_verification_display()
        self.validation_peak_plot.clear()
        self.validation_status.setText("검증 관측 준비 중")
        self._pll_start_validated=False
        self._pll_validation_failed=True
        self._initial_parameters=None
        self._initial_resonance_result=None
        self._last_peak_refinement=None
        self._zero_recording_requested = (self._request_zero_recording_once or
            (not self._request_tracking_check_once and
             self.pll_activation_strategy.currentData() == "error_zero"))
        self._tracking_check_requested = self._request_tracking_check_once or self._zero_recording_requested
        self._zero_tracking_evidence = None
        try:
            if not self._tracking_check_requested:
                self._validation_settings()
        except ValueError as exc:
            self._abort_pll_start(str(exc))
            return False
        p=self._fpga_parameters()
        low,high=self.f_start_spin.value(),self.f_stop_spin.value()
        self._initial_capture_span=self.pll_range_spin.value()
        # Sweeper coverage supplies acquisition bounds independently of PLL
        # capture limits. Known swept peaks bound the chosen mode. Never expand into a known
        # neighboring mode merely to recover a mistyped starting frequency.
        peaks=sorted(float(item[0]) for item in self._peak_candidates)
        reference=p.frequency_hz
        fit=self.last_resonance_fit
        if fit is not None and low<fit.f0_hz<high: reference=float(fit.f0_hz)
        low,high=verification_bounds(reference,low,high,peaks)
        # These stages are mandatory for a validated particle acquisition.
        self.fpga_auto_delay_check.setChecked(True)
        self.fpga_peak_auto_check.setChecked(True)
        self._initial_outcome=None
        worker=InitialResonanceWorker(self.fpga,p,low=low,high=high,reference=reference)
        self.fpga_initial_worker=worker
        self._initial_locked=[]
        for widget in list(self._settings_widgets().values())+self.findChildren(QPushButton):
            if widget is self.pll_enable_btn or widget.objectName()=="emergency_stop": continue
            self._initial_locked.append((widget,widget.isEnabled()))
        for widget,_ in self._initial_locked: widget.setEnabled(False)
        worker.completed.connect(lambda result,source=worker:self._initial_completed(result)
            if self.fpga_initial_worker is source else None)
        worker.failed.connect(lambda message,source=worker:self._initial_failed(message)
            if self.fpga_initial_worker is source else None)
        worker.progress.connect(lambda message,source=worker:self.pll_design_label.setText(message)
            if self.fpga_initial_worker is source else None)
        worker.finished.connect(lambda source=worker:self._initial_finished()
            if self.fpga_initial_worker is source else None)
        self.pll_enable_btn.setText("초기 공진 검증 중…")
        self.pll_activation_strategy.setEnabled(False)
        worker.start()
        return True

    def _initial_completed(self,result): self._initial_outcome=(True,result)
    def _initial_failed(self,message): self._initial_outcome=(False,message)

    def _initial_finished(self):
        for widget,enabled in self._initial_locked: widget.setEnabled(enabled)
        self._initial_locked=[]
        self.fpga_initial_worker=None
        if not self.pll_enable_btn.isChecked(): return
        success,value=self._initial_outcome or (False,"초기 공진 결과 없음")
        if not success:
            self._abort_pll_start(value)
            return
        self.pll_center_spin.setValue(value["frequency_hz"])
        self.pll_q_spin.setValue(value["q"])
        # Recentring must not move the capture range into a neighboring mode.
        span=min(getattr(self,"_initial_capture_span",self.pll_range_spin.value()),
                 value["frequency_hz"]-value["low_hz"],value["high_hz"]-value["frequency_hz"])
        if span<=0:
            self._abort_pll_start("검증된 피크의 capture range 확보 실패")
            return
        self.pll_range_spin.setValue(span)
        self._initial_resonance_result=value
        self._initial_parameters=self._fpga_parameters()
        self.pll_design_label.setText(f"초기 공진 확인: {value['original_frequency_hz']:.3f} → {value['frequency_hz']:.3f} Hz")
        if not self._start_fpga_delay_calibration(start_tracking=True):
            self._abort_pll_start("error 영점 보정을 시작하지 못했습니다.")

    def _abort_pll_start(self,message):
        self._pll_start_validated=False
        self._pll_validation_failed=True
        self._start_pll_after_delay=False
        self._tracking_check_requested=False
        self._zero_recording_requested=False
        self._zero_tracking_evidence=None
        try:
            if self.fpga:
                self.fpga.stop_output()
                self.fpga.stop_stream()
        except Exception as exc:
            message+=f" · 출력 정지 확인 실패: {exc}"
        self.pll_enable_btn.blockSignals(True)
        self.pll_enable_btn.setChecked(False)
        self.pll_enable_btn.blockSignals(False)
        self.pll_enable_btn.setText("PLL 활성화")
        self.pll_activation_strategy.setEnabled(True)
        self.pll_design_label.setText("PLL 시작 중단: "+message)
        self.pll_locked_label.setWordWrap(True)
        self.pll_locked_label.setText("PLL 시작 검증 실패 · " + str(message))
        self.pll_locked_label.setToolTip(str(message))
        self.plotter_start_btn.setEnabled(False)

    def start_fpga_peak_refinement(self):
        if self._zero_recording_requested:
            return
        if not self.fpga or not self.pll_enable_btn.isChecked():
            QMessageBox.warning(self,"폐루프 delay","먼저 PLL tracking을 활성화하세요.")
            return
        if self._auto_busy() or self.baseline_active or self.pingpong_active:
            return
        for name in ("sweep_worker","fpga_delay_worker","fpga_error_worker","fpga_response_worker"):
            worker=getattr(self,name,None)
            if worker and worker.isRunning():
                return
        if self.plotter_worker and self.plotter_worker.isRunning():
            self.stop_plotter()
        self._peak_outcome=None
        self._pll_start_validated=False
        self._last_peak_refinement=None
        self._peak_restore_failed=False
        try:
            policy = self._validation_settings()
        except ValueError as exc:
            QMessageBox.warning(self, "PLL 검증 설정", str(exc))
            return
        self.validation_peak_plot.clear()
        self.validation_status.setText("진폭 안정화 관측 준비 중")
        worker=ClosedLoopDelayWorker(self.fpga,half_width=self.fpga_peak_width_spin.value(),validation_settings=policy)
        worker.diagnostic.connect(self._show_validation_diagnostic)
        self.fpga_peak_worker=worker
        self._peak_locked=[]
        for widget in list(self._settings_widgets().values())+self.findChildren(QPushButton):
            if widget is self.pll_enable_btn or widget.objectName()=="emergency_stop":
                continue
            self._peak_locked.append((widget,widget.isEnabled()))
        for widget,_ in self._peak_locked:
            widget.setEnabled(False)
        worker.progress.connect(self.fpga_peak_label.setText)
        worker.completed.connect(self._peak_completed)
        worker.failed.connect(self._peak_failed)
        worker.finished.connect(self._peak_finished)
        self.fpga_peak_label.setText("폐루프 delay 탐색 중 · 입자 기록 일시 중단")
        worker.start()

    def _peak_completed(self,result):
        self._peak_outcome=(True,result)

    def _peak_failed(self,message):
        self._peak_outcome=(False,message)
        self._peak_restore_failed=message.startswith("PLL delay/mode 복구 실패")

    def _peak_finished(self):
        for widget,enabled in self._peak_locked:
            widget.setEnabled(enabled)
        self._peak_locked=[]
        self.fpga_peak_worker=None
        success,value=self._peak_outcome or (False,"탐색 결과 없음")
        if success:
            self._pll_start_validated=True
            self._pll_validation_failed=False
            self.fpga_pll_delay_spin.setValue(value["delay_turns"])
            self._last_peak_refinement=value
            self.fpga_peak_label.setText(f"진폭 최대 구간 확인: delay={value['delay_turns']:.6f} turn · "
                                         f"f={value['peak']['frequency_hz']:.3f} Hz · AGC 원래 상태 복구")
            self.fpga_peak_label.setToolTip(value["path"])
            resolution=value.get("split_resolution",{}).get("status")
            if resolution=="mergeable":
                self.fpga_peak_label.setText(self.fpga_peak_label.text()+" · 반복 측정 후 최대 후보 통합")
                self.fpga_peak_label.setToolTip(value["path"]+"\n"+value.get("split_summary",""))
            elif resolution=="unique_after_repeat":
                self.fpga_peak_label.setText(self.fpga_peak_label.text()+" · 반복 측정에서 단일 최대 구간 확인")
            self._last_step_response=None
            self._last_step_response_context=None
        else:
            self.fpga_peak_label.setText(f"진폭 최대점 미확인: {value}")
            self._abort_pll_start(str(value))
            return
        if getattr(self,"_peak_restore_failed",False):
            self.pll_enable_btn.blockSignals(True)
            self.pll_enable_btn.setChecked(False)
            self.pll_enable_btn.blockSignals(False)
            self.pll_enable_btn.setText("PLL 활성화")
            self.pll_locked_label.setText("FPGA 복구 실패 · 출력 상태 확인 필요")
            return
        p=self.fpga.last_parameters if self.fpga else None
        if self.pll_enable_btn.isChecked() and p and p.mode.run:
            self.start_plotter()

    def _stop_peak_refinement(self):
        tracking = self.fpga_tracking_check_worker
        if tracking is not None:
            tracking.stop()
            if not tracking.wait(1000):
                return False
            self._finish_tracking_check(tracking)
            if self.pll_enable_btn.isChecked():
                self.pll_enable_btn.setChecked(False)
        initial=getattr(self,"fpga_initial_worker",None)
        if initial and initial.isRunning():
            initial.stop()
            if not initial.wait(3000): return False
        worker=getattr(self,"fpga_peak_worker",None)
        if worker and worker.isRunning():
            worker.stop()
            return worker.wait(3000)
        return True
