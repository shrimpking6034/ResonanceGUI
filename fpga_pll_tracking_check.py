"""Read-only frequency observation at a freshly calibrated PLL error zero."""
from collections import deque
import time

import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal

from fpga_registers import pll_update_rate_hz


class PLLTrackingCheckWorker(QThread):
    observation = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, controller, parameters):
        super().__init__()
        self.controller = controller
        self.parameters = parameters
        self.stopped = False
        self.stop_after_ready = False
        self.ready_sample = None
        self.ready_rate_hz = None

    def stop(self):
        self.stopped = True

    def _now(self):
        return time.monotonic()

    def _wait(self):
        self.msleep(10)

    def run(self):
        p = self.parameters
        width = p.maximum_frequency_hz-p.minimum_frequency_hz
        low = p.minimum_frequency_hz+.02*width
        high = p.maximum_frequency_hz-.02*width
        near = min(.25*p.frequency_hz/p.resonator_q, .45*width)
        expected_rate = pll_update_rate_hz(p.cic_rate)
        started = self._now()
        ignore_before = started+.5
        last_data = last_emit = started
        last_stamp = None
        healthy_since = None
        medians = deque()
        samples = 0
        ready = False
        try:
            while not self.stopped:
                now = self._now()
                if self.controller.dropped_local_batches:
                    raise RuntimeError("Local UDP queue loss")
                receiver = self.controller.receiver
                if receiver is not None and receiver.error is not None:
                    raise RuntimeError(f"UDP receiver: {receiver.error}")
                for batch in self.controller.drain_stream(100):
                    if self.stopped:
                        return
                    stamp = batch.host_monotonic_s
                    if batch.channel != self.controller.channel or stamp < ignore_before:
                        continue
                    if batch.missing_packets or batch.sequence_classification in ("gap", "restart"):
                        raise RuntimeError("UDP stream discontinuity")
                    values = np.asarray(batch.values, dtype=float)
                    if not len(values):
                        continue
                    if not np.all(np.isfinite(values)):
                        raise RuntimeError("Invalid frequency data")
                    if last_stamp is not None and stamp-last_stamp >= 1.:
                        if ready:
                            raise RuntimeError("Frequency stream stopped for at least 1 s")
                        healthy_since = None
                        medians.clear()
                        samples = 0
                    last_stamp = stamp
                    last_data = now
                    if np.any((values <= low) | (values >= high)):
                        if ready:
                            raise RuntimeError(
                                f"Frequency reached the PLL capture boundary: "
                                f"{values.min():.3f}..{values.max():.3f} Hz; "
                                f"allowed {low:.3f}..{high:.3f} Hz")
                        healthy_since = None
                        medians.clear()
                        samples = 0
                        continue
                    if healthy_since is None:
                        healthy_since = stamp
                    medians.append((stamp, float(np.median(values)), len(values)))
                    samples += len(values)
                    while medians and medians[0][0] < stamp-1.1:
                        samples -= medians.popleft()[2]
                    enough = (stamp-healthy_since >= 1. and len(medians) >= 3
                              and samples >= .5*expected_rate)
                    if enough:
                        recent = np.array([v[1] for v in medians])
                        center = float(np.median(recent))
                        jitter = float(1.4826*np.median(abs(recent-center)))
                        stable = abs(center-p.frequency_hz) <= near and jitter <= near/4
                        if self.stop_after_ready:
                            window = stamp-medians[0][0]
                            delivery_rate = (samples-medians[0][2])/window if window > 0 else 0.
                            stable = stable and abs(delivery_rate/expected_rate-1.) <= .10
                        if ready and not stable:
                            raise RuntimeError(
                                f"Tracking left the stable region around the chosen resonance: "
                                f"offset {center-p.frequency_hz:+.3f} Hz (limit ±{near:.3f}), "
                                f"jitter {jitter:.3f} Hz (limit {near/4:.3f})")
                        if stable:
                            ready = True
                            if self.stop_after_ready:
                                self.ready_sample = (stamp-started, center, jitter)
                                self.ready_rate_hz = delivery_rate
                                return
                            if now-last_emit >= .1:
                                self.observation.emit((stamp-started, center, jitter))
                                last_emit = now
                    elif ready and now-last_emit > 1.5:
                        raise RuntimeError("Insufficient continuous frequency samples")
                if not ready and now-started >= 6.:
                    raise RuntimeError("Stable frequency tracking was not established within 6 s")
                if ready and now-last_data >= 1.:
                    raise RuntimeError("Frequency stream stopped for at least 1 s")
                self._wait()
        except Exception as exc:
            if not self.stopped:
                self.failed.emit(str(exc))
