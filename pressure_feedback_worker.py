"""Exclusive paired AO ownership for one fixed-direction feedback session.

The GUI may forward AI samples but never writes AO while this worker owns it.
Stop is latched; a zero request takes priority over every computed correction.
"""
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import threading
import time

from PyQt5.QtCore import QThread, pyqtSignal

from pressure_feedback import DifferentialPressureController, PressureFault


class PressureFeedbackWorker(QThread):
    applied = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, settings, initial_pair, channels, task_factory, log_path, parent=None,
                 calibration_id="nominal-unverified"):
        super().__init__(parent)
        self.controller = DifferentialPressureController(settings, initial_pair)
        self.channels = tuple(channels)
        if len(self.channels) != 2 or task_factory is None:
            raise ValueError("실제 두 AO 채널과 NI-DAQ 연결이 필요합니다.")
        self.task_factory = task_factory
        self.log_path = Path(log_path)
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._sample = None
        self._stopping = False
        self._zero = False
        self._reason = "자동 보정 해제: 마지막 출력 유지"
        self.last_pair = tuple(initial_pair)
        self.output_known = True
        self.error = None
        self.result = None
        self._log = None
        self.calibration_id = str(calibration_id)

    def submit_sample(self, raw_a, raw_b, sample_t):
        with self._lock:
            if self._stopping:
                return
            # Invalid data must not be silently overwritten by the next valid sample.
            try:
                self.controller.settings.pressures(raw_a, raw_b)
            except PressureFault as exc:
                self._stopping = True
                self._zero = exc.zero
                self.error = str(exc)
            else:
                if self._sample is None or sample_t > self._sample[2]:
                    self._sample = (float(raw_a), float(raw_b), float(sample_t))
        self._wake.set()

    def stop(self, *, zero=False, reason=None):
        with self._lock:
            self._stopping = True
            self._zero = self._zero or zero
            if reason:
                self._reason = reason
        self._wake.set()

    def fail(self, reason):
        with self._lock:
            self.error = str(reason)
            self._stopping = True
        self._wake.set()

    def _record(self, event, **values):
        self._log.write(json.dumps(dict(event=event,
            timestamp_local=datetime.now().astimezone().isoformat(timespec="microseconds"),
            host_monotonic_s=time.monotonic(), **values), ensure_ascii=False, allow_nan=False) + "\n")
        self._log.flush()

    def _write(self, task, pair):
        try:
            task.write(list(pair), auto_start=True, timeout=.2)
        except Exception:
            self.output_known = False
            raise
        self.last_pair = tuple(pair)
        self.output_known = True

    def run(self):
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("x", encoding="utf-8") as log:
                self._log = log
                self._record("start", settings=asdict(self.controller.settings),
                             initial_pair=self.last_pair, channels=self.channels,
                             calibration_id=self.calibration_id,
                             precision="unverified; nominal ITV monitor")
                # Do not acquire or write hardware if stop was requested before launch.
                with self._lock:
                    if self._stopping:
                        if not self._zero:
                            return
                    elif self._sample is None:
                        raise PressureFault("자동 제어 시작 전 유효한 압력 샘플이 필요합니다.")
                with self.task_factory() as task:
                    for channel in self.channels:
                        task.ao_channels.add_ao_voltage_chan(channel, min_val=0., max_val=10.)
                    try:
                        self._control(task)
                    except PressureFault as exc:
                        self.error = str(exc)
                        with self._lock:
                            self._zero = self._zero or exc.zero
                    except Exception as exc:
                        self.error = "DAQ/기록 오류: " + str(exc)
                        # A failed write leaves the physical outputs unknown.
                        with self._lock:
                            self._zero = True
                    finally:
                        # The same owner writes zero AFTER any in-flight correction.
                        with self._lock:
                            self._stopping = True
                            if self._zero:
                                try:
                                    self._write(task, (0., 0.))
                                except Exception as exc:
                                    self.error = (self.error or "") + " / 0 V 출력 실패: " + str(exc)
                        self._record("stop", reason=self.error or self._reason,
                                     output_known=self.output_known, final_pair=self.last_pair,
                                     zero_requested=self._zero)
        except Exception as exc:
            self.error = (self.error + " / " if self.error else "") + str(exc)
        finally:
            self._log = None
            if self.error:
                self.failed.emit(self.error)

    def _control(self, task):
        last_seen = None
        while True:
            with self._lock:
                if self._stopping:
                    return
                sample = self._sample
            now = time.monotonic()
            if sample is None:
                raise PressureFault("압력 샘플 없음")
            self.controller.check_age(now, sample[2])
            if sample[2] != last_seen:
                result = self.controller.step(*sample, now)
                last_seen = sample[2]
                pa, pb = self.controller.settings.pressures(*sample[:2])
                self._record("sample", raw_a_v=sample[0], raw_b_v=sample[1],
                             pressure_a_kpa=pa, pressure_b_kpa=pb, measured_dp_kpa=pa-pb,
                             sample_monotonic_s=sample[2], age_s=now-sample[2])
                if result is not None:
                    with self._lock:
                        if self._stopping:
                            continue
                        self._write(task, (result["ao0_v"], result["ao1_v"]))
                        result.update(raw_a_v=sample[0], raw_b_v=sample[1],
                                      write_monotonic_s=time.monotonic())
                        self.result = result
                        self._record("update", **result)
                        self.applied.emit(dict(result))
            self._wake.wait(.05)
            self._wake.clear()
