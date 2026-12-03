"""Fixed-direction differential-pressure UI and exclusive AO handoff."""
from dataclasses import asdict
from datetime import datetime
import time
import uuid

from PyQt5.QtWidgets import (QDoubleSpinBox, QGroupBox, QGridLayout, QLabel,
                            QLineEdit, QMessageBox, QPushButton)

from pressure_feedback import PressureFeedbackSettings, PressureFault
from pressure_feedback_worker import PressureFeedbackWorker


class PressureFeedbackMixin:
    def _init_pressure_feedback(self):
        self.pressure_feedback_worker = None
        self.pressure_feedback_result = None
        self.pressure_feedback_log_path = None
        self.pressure_output_verified = False
        self._pressure_feedback_stopping = False
        self._pressure_feedback_locked = []
        self.pressure_raw_sample = None
        self.pressure_sample_id = 0

    def _pressure_feedback_busy(self):
        # Ownership lasts through task closure AND the GUI handoff.
        return self.pressure_feedback_worker is not None

    def _build_pressure_feedback_controls(self, layout, row, hardware):
        self._pressure_feedback_hardware = hardware
        box = QGroupBox("목표 차압 자동 유지 — 고정 방향")
        grid = QGridLayout(box)
        self.pressure_target_kpa_spin = self._pressure_spin(0, 15, 5, 3, .1)
        self.pressure_tolerance_kpa_spin = self._pressure_spin(.01, 5, .1, 3, .01)
        grid.addWidget(QLabel("목표 차압 크기 (kPa):"), 0, 0)
        grid.addWidget(self.pressure_target_kpa_spin, 0, 1)
        grid.addWidget(QLabel("허용오차 설정 (kPa):"), 1, 0)
        grid.addWidget(self.pressure_tolerance_kpa_spin, 1, 1)
        self.pressure_base_apply_btn = QPushButton("① 기본 전압 적용 (AO0 = AO1)")
        self.pressure_base_apply_btn.clicked.connect(self._apply_pressure_base)
        grid.addWidget(self.pressure_base_apply_btn, 2, 0, 1, 2)
        self.pressure_feedback_start_btn = QPushButton("② 유효한 압력 확인 후 자동 유지 시작")
        self.pressure_feedback_start_btn.clicked.connect(self._start_pressure_feedback)
        grid.addWidget(self.pressure_feedback_start_btn, 3, 0, 1, 2)
        self.pressure_feedback_stop_btn = QPushButton("자동 보정 해제 · 마지막 전압 유지")
        self.pressure_feedback_stop_btn.clicked.connect(lambda: self._stop_pressure_feedback())
        self.pressure_feedback_stop_btn.setEnabled(False)
        grid.addWidget(self.pressure_feedback_stop_btn, 4, 0, 1, 2)
        self.pressure_feedback_status = QLabel("OFF · 기본 전압 적용 → 실제 압력 읽기 → 자동 유지 시작")
        self.pressure_feedback_status.setWordWrap(True)
        grid.addWidget(self.pressure_feedback_status, 5, 0, 1, 2)
        note = QLabel("방향은 위 설정 사용 · 기본 전압의 평균 유지\n"
                      "내장 모니터 기반: 실제 ±0.1 kPa 정확도 미검증\n"
                      "압력 데이터 중단 시 보정 해제 · 핑퐁/자동 실험과 동시 실행 불가")
        note.setWordWrap(True)
        grid.addWidget(note, 6, 0, 1, 2)

        self.pressure_feedback_advanced = QGroupBox("교정·PI 설정 (초기 이득은 시험값)")
        advanced = QGridLayout(self.pressure_feedback_advanced)
        definitions = [
            ("pressure_kp_spin", "P (V/kPa)", 0, 1, .002, 5, .001),
            ("pressure_ki_spin", "I (V/kPa/s)", 0, 1, .002, 5, .001),
            ("pressure_plant_gain_spin", "차동 전압→차압 초기 이득 (kPa/V)", .01, 10000, 90, 3, 1),
            ("pressure_target_slew_spin", "목표 변화 한도 (kPa/s)", .01, 50, 1, 3, .1),
            ("pressure_output_slew_spin", "차동 전압 변화 한도 (V/s)", .0001, 1, .02, 4, .001),
            ("pressure_delta_limit_spin", "차동 전압 한도 |AO0−AO1| (V)", .001, 10, .5, 3, .01),
            ("pressure_max_kpa_spin", "개별 압력 상한 (kPa)", 1, 900, 200, 2, 1),
            ("pressure_a_gain_spin", "A 교정: 명목 압력 × 기울기", .01, 10, 1, 5, .001),
            ("pressure_a_offset_spin", "A 교정: 더할 오프셋 (kPa)", -900, 900, 0, 3, .1),
            ("pressure_b_gain_spin", "B 교정: 명목 압력 × 기울기", .01, 10, 1, 5, .001),
            ("pressure_b_offset_spin", "B 교정: 더할 오프셋 (kPa)", -900, 900, 0, 3, .1),
        ]
        self._pressure_setting_names = [name for name, *_ in definitions]
        for index, (name, label, low, high, value, decimals, step) in enumerate(definitions):
            widget = self._pressure_spin(low, high, value, decimals, step)
            setattr(self, name, widget)
            advanced.addWidget(QLabel(label), index, 0)
            advanced.addWidget(widget, index, 1)
        self.pressure_calibration_name = QLineEdit("nominal-unverified")
        advanced.addWidget(QLabel("교정 식별자 (기준기 검증 정보)"), len(definitions), 0)
        advanced.addWidget(self.pressure_calibration_name, len(definitions), 1)
        from collapsible_section import CollapsibleSection
        grid.addWidget(CollapsibleSection(self.pressure_feedback_advanced.title(),
                                         self.pressure_feedback_advanced), 7, 0, 1, 2)
        layout.addWidget(box, row, 0, 1, 3)

    @staticmethod
    def _pressure_spin(low, high, value, decimals, step):
        spin = QDoubleSpinBox()
        spin.setRange(low, high)
        spin.setDecimals(decimals)
        spin.setSingleStep(step)
        spin.setValue(value)
        return spin

    def _pressure_feedback_settings_widgets(self):
        return {name: getattr(self, name) for name in
                self._pressure_setting_names + ["pressure_target_kpa_spin", "pressure_tolerance_kpa_spin",
                                               "pp_base_v_spin", "pp_delta_v_spin", "pressure_direction_combo",
                                               "pressure_calibration_name"]}

    def _pressure_feedback_settings(self):
        sign = 1 if self.pressure_direction_combo.currentIndex() == 0 else -1
        return PressureFeedbackSettings(
            base_v=self.pp_base_v_spin.value(),
            target_kpa=sign * self.pressure_target_kpa_spin.value(),
            tolerance_kpa=self.pressure_tolerance_kpa_spin.value(),
            kp_v_per_kpa=self.pressure_kp_spin.value(), ki_v_per_kpa_s=self.pressure_ki_spin.value(),
            plant_kpa_per_v=self.pressure_plant_gain_spin.value(),
            target_slew_kpa_s=self.pressure_target_slew_spin.value(),
            output_slew_v_s=self.pressure_output_slew_spin.value(),
            max_delta_v=self.pressure_delta_limit_spin.value(), max_pressure_kpa=self.pressure_max_kpa_spin.value(),
            a_gain=self.pressure_a_gain_spin.value(), a_offset_kpa=self.pressure_a_offset_spin.value(),
            b_gain=self.pressure_b_gain_spin.value(), b_offset_kpa=self.pressure_b_offset_spin.value()).validate()

    def _apply_pressure_base(self):
        if self._pressure_feedback_busy() or self._auto_busy():
            return
        base = self.pp_base_v_spin.value()
        self._write_pressure_pair(base, base)

    def _start_pressure_feedback(self):
        if self._pressure_feedback_busy():
            return
        try:
            driver, channels, state_dir = self._pressure_feedback_hardware()
            if driver is None or not self.pressure_output_verified:
                raise ValueError("NI-DAQ 연결 후 기본 전압을 실제 장비에 먼저 적용하세요.")
            if self.pingpong_active or self._auto_busy():
                raise ValueError("핑퐁/자동 실험을 중지한 뒤 차압 자동 유지를 시작하세요.")
            if (not self.pressure_monitor_btn.isChecked() or self.pressure_worker is None
                    or not self.pressure_worker.isRunning() or self.pressure_raw_sample is None):
                raise ValueError("먼저 실제 압력 읽기를 시작하고 유효한 AI0/AI1 값을 확인하세요.")
            settings = self._pressure_feedback_settings()
            raw_a, raw_b, sample_t = self.pressure_raw_sample
            if not 0 <= time.monotonic() - sample_t < settings.stale_s:
                raise ValueError("압력 데이터가 오래되었습니다. 새 측정값을 기다리세요.")
            settings.pressures(raw_a, raw_b)
            pair = tuple(self.pressure_commands[channel] for channel in channels)
            path = state_dir / "pressure_feedback" / (
                datetime.now().strftime("pressure_%Y%m%d_%H%M%S_") + uuid.uuid4().hex + ".jsonl")
            worker = PressureFeedbackWorker(settings, pair, channels, driver.Task, path, self,
                                            calibration_id=self.pressure_calibration_name.text().strip())
            worker.submit_sample(raw_a, raw_b, sample_t)
            worker.applied.connect(self._pressure_feedback_received)
            worker.finished.connect(self._pressure_feedback_finished)
            self.pressure_feedback_worker = worker
            self.pressure_feedback_result = None
            self.pressure_feedback_log_path = str(path)
            self._pressure_feedback_stopping = False
            self._switch_event_pending = True  # Mode transition, never every PI correction.
            self._lock_pressure_feedback_controls(True)
            self.pressure_feedback_status.setText("STARTING · 첫 압력/출력 확인 중 · 정확도 미검증")
            self.pressure_feedback_status.setToolTip(str(path))
            self._pressure_feedback_event("start", **self._pressure_feedback_metadata())
            worker.start()
        except (ValueError, PressureFault) as exc:
            QMessageBox.warning(self, "차압 자동 유지 시작 불가", str(exc))

    def _lock_pressure_feedback_controls(self, locked):
        if locked:
            widgets = [self.pressure_apply_btn, self.pressure_base_apply_btn,
                       self.pp_base_v_spin, self.pp_delta_v_spin, self.pressure_direction_combo,
                       self.pressure_monitor_btn, self.pressure_feedback_start_btn,
                       self.pressure_feedback_advanced, self.pp_start_btn,
                       *self._pressure_feedback_settings_widgets().values()]
            self._pressure_feedback_locked = [(w, w.isEnabled()) for w in widgets]
            for widget, _ in self._pressure_feedback_locked:
                widget.setEnabled(False)
        else:
            for widget, enabled in self._pressure_feedback_locked:
                widget.setEnabled(enabled)
            self._pressure_feedback_locked = []
        self.pressure_feedback_stop_btn.setEnabled(locked)

    def _pressure_feedback_applied(self, worker, result):
        if worker is None or worker is not self.pressure_feedback_worker or self._pressure_feedback_stopping:
            return
        self.pressure_commands.update(zip(worker.channels, (result["ao0_v"], result["ao1_v"])))
        self.pressure_feedback_result = result
        self.pressure_applied_label.setText(
            f"현재 명령: AO0 {result['ao0_v']:.4f} V / AO1 {result['ao1_v']:.4f} V")
        state = {"RAMP": "목표로 이동 중", "TRACKING": "보정 중", "STABLE": "측정값 허용범위 유지",
                 "LIMITED": "출력 한도"}[result["state"]]
        self.pressure_feedback_status.setText(
            f"{state} · 목표 {result['target_dp_kpa']:+.3f} kPa\n"
            f"실측 {result['measured_dp_kpa']:+.3f} · 오차 {result['error_kpa']:+.3f} kPa\n"
            "내장 모니터 기반 · 실제 정확도 미검증")

    def _pressure_feedback_received(self, result):
        self._pressure_feedback_applied(self.sender(), result)

    def _pressure_feedback_finished(self):
        self._finish_pressure_feedback(self.sender())

    def _stop_pressure_feedback(self, *, zero=False, reason=None, fault=False):
        worker = self.pressure_feedback_worker
        if worker is None:
            return True
        self._pressure_feedback_stopping = True
        if fault:
            worker.fail(reason or "압력 읽기 오류")
        worker.stop(zero=zero, reason=reason)
        self.pressure_feedback_stop_btn.setEnabled(False)
        self.pressure_feedback_status.setText("자동 보정 종료·출력 정리 중…")
        if worker.wait(1000):
            self._finish_pressure_feedback(worker)
            return not zero or (worker.output_known and worker.last_pair == (0., 0.))
        # Keep ownership and block ALL other writers until the task really closes.
        self.pressure_feedback_status.setText("DAQ 종료 대기 · 다른 출력 명령 차단 중")
        return False

    def _finish_pressure_feedback(self, worker):
        if worker is None or worker is not self.pressure_feedback_worker:
            return
        # Drop callbacks before releasing ownership. Queued signals can outlive
        # a synchronous stop()/wait() and must never retain a deleted UI sender.
        worker.applied.disconnect(self._pressure_feedback_received)
        worker.finished.disconnect(self._pressure_feedback_finished)
        self.pressure_feedback_worker = None
        self._pressure_feedback_stopping = False
        self.pressure_feedback_result = None
        self.pressure_output_verified = worker.output_known
        self.pressure_commands.update(zip(worker.channels, worker.last_pair))
        a, b = worker.last_pair
        suffix = "" if worker.output_known else " · 실제 출력 미확인"
        self.pressure_applied_label.setText(f"마지막 명령: AO0 {a:.4f} V / AO1 {b:.4f} V{suffix}")
        self.pressure_feedback_status.setText("FAULT · " + worker.error if worker.error else
            "OFF · " + ("두 출력 0 V 명령 완료" if (a, b) == (0., 0.) else "마지막 전압 유지"))
        self._pressure_feedback_event("stop", error=worker.error, final_pair=list(worker.last_pair),
                                      output_known=worker.output_known, control_log=str(worker.log_path))
        self._switch_event_pending = True
        self._lock_pressure_feedback_controls(False)
        worker.deleteLater()

    def _pressure_feedback_event(self, event, **values):
        if self.measurement_metadata:
            self.measurement_metadata.setdefault("Pressure_feedback_events", []).append(dict(
                event=event, timestamp_local=datetime.now().astimezone().isoformat(timespec="microseconds"),
                **values))

    def _pressure_feedback_metadata(self):
        worker = self.pressure_feedback_worker
        return dict(mode="differential_feedback" if worker else "manual_voltage",
                    settings=asdict(worker.controller.settings) if worker else None,
                    calibration_id=self.pressure_calibration_name.text().strip(),
                    accuracy="unverified; built-in nominal ITV monitor with affine correction",
                    control_log=self.pressure_feedback_log_path,
                    acquisition="host AI ~5 Hz; output updates at most ~2 Hz; not hardware synchronized")

    def _pressure_feedback_direction(self):
        """Stable measured sign only; return None while ramping or data are stale."""
        result = self.pressure_feedback_result
        if self._pressure_feedback_stopping or not result or not result["stable"]:
            return None
        if self.pressure_raw_sample is None or not 0 <= time.monotonic() - self.pressure_raw_sample[2] < 1:
            return None
        worker = self.pressure_feedback_worker
        if worker is None or worker.error or not worker.output_known:
            return None
        try:
            pa, pb = worker.controller.settings.pressures(*self.pressure_raw_sample[:2])
        except PressureFault:
            return None
        target = worker.controller.settings.target_kpa
        if abs(target) <= worker.controller.settings.tolerance_kpa or target * (pa - pb) <= 0:
            return None
        if abs(target - (pa - pb)) > worker.controller.settings.tolerance_kpa:
            return None
        return "A_to_B" if pa > pb else "B_to_A"

    def _pressure_feedback_raw_fields(self):
        worker = self.pressure_feedback_worker
        age = None if self.pressure_sample_time is None else time.monotonic() - self.pressure_sample_time
        return ["differential_feedback" if worker else "manual_voltage",
                worker.controller.settings.target_kpa if worker else "",
                (self.pressure_feedback_result or {}).get("state", "STARTING") if worker else "OFF",
                age, self.pressure_sample_id, self.pressure_feedback_log_path or ""]
