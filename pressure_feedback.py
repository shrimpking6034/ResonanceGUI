"""Hardware-independent, fixed-common-voltage differential pressure controller.

All times are monotonic seconds; update frequency is not loop bandwidth.
Nominal ITV monitor readings do not establish metrological accuracy.
"""
from dataclasses import asdict, dataclass
import math


class PressureFault(RuntimeError):
    def __init__(self, message, *, zero=False):
        super().__init__(message)
        self.zero = zero


@dataclass(frozen=True)
class PressureFeedbackSettings:
    base_v: float
    target_kpa: float
    tolerance_kpa: float = .1
    kp_v_per_kpa: float = .002
    ki_v_per_kpa_s: float = .002
    plant_kpa_per_v: float = 90.
    target_slew_kpa_s: float = 1.
    output_slew_v_s: float = .02
    max_delta_v: float = .5
    max_pressure_kpa: float = 200.
    update_s: float = .5
    stale_s: float = 1.
    filter_s: float = .5
    settle_s: float = 2.
    saturation_s: float = 10.
    a_gain: float = 1.
    a_offset_kpa: float = 0.
    b_gain: float = 1.
    b_offset_kpa: float = 0.

    def validate(self):
        if not all(math.isfinite(v) for v in asdict(self).values()):
            raise ValueError("압력 제어 설정은 유한한 값이어야 합니다.")
        if not 0 < self.base_v < 10 or abs(self.target_kpa) > 15:
            raise ValueError("기본 전압은 0–10 V 사이, 목표 차압은 ±15 kPa 이내여야 합니다.")
        if self.kp_v_per_kpa < 0 or self.ki_v_per_kpa_s < 0:
            raise ValueError("PI 이득은 음수일 수 없습니다.")
        positive = (self.tolerance_kpa, self.plant_kpa_per_v, self.target_slew_kpa_s,
                    self.output_slew_v_s, self.max_delta_v, self.max_pressure_kpa,
                    self.update_s, self.stale_s, self.settle_s, self.saturation_s,
                    self.a_gain, self.b_gain)
        if min(positive) <= 0 or self.filter_s < 0 or self.update_s >= self.stale_s:
            raise ValueError("압력 범위·속도·시간·교정 기울기를 확인하세요.")
        if self.max_pressure_kpa > 900 or self.max_delta_v > 10:
            raise ValueError("최대 압력은 900 kPa, 차동 전압은 10 V 이내여야 합니다.")
        if abs(self.target_kpa) >= self.max_pressure_kpa:
            raise ValueError("목표 차압은 개별 압력 상한보다 작아야 합니다.")
        return self

    @property
    def differential_limit_v(self):
        return min(self.max_delta_v, 2 * min(self.base_v, 10 - self.base_v))

    def pressures(self, raw_a, raw_b):
        if not all(math.isfinite(v) and 1 <= v <= 5 for v in (raw_a, raw_b)):
            raise PressureFault("압력 모니터 무효: AI0/AI1의 유효 범위는 1–5 V입니다.")
        pa = self.a_gain * (1 + (raw_a - 1) * 899 / 4) + self.a_offset_kpa
        pb = self.b_gain * (1 + (raw_b - 1) * 899 / 4) + self.b_offset_kpa
        if not all(math.isfinite(v) and v >= 0 for v in (pa, pb)):
            raise PressureFault("교정된 압력이 유효하지 않습니다.")
        if max(pa, pb) > self.max_pressure_kpa:
            raise PressureFault("개별 압력 상한 초과: 두 출력을 0 V로 요청합니다.", zero=True)
        return pa, pb


def _clip(value, low, high):
    return max(low, min(high, value))


class DifferentialPressureController:
    def __init__(self, settings, initial_pair):
        self.settings = settings.validate()
        a, b = map(float, initial_pair)
        if not all(math.isfinite(v) and 0 <= v <= 10 for v in (a, b)):
            raise ValueError("시작 출력 전압이 유효하지 않습니다.")
        if abs((a + b) / 2 - settings.base_v) > .00001:
            raise ValueError("먼저 현재 기본 전압을 수동 적용하세요. 자동 시작 시 평균 전압을 바꾸지 않습니다.")
        if abs(a - b) > settings.differential_limit_v + 1e-9:
            raise ValueError("현재 차동 전압이 자동 제어의 출력 한도를 초과합니다.")
        self.u = a - b
        self.last_sample_t = None
        self.last_update_t = None
        self.filtered_dp = None
        self.reference = None
        self.integral = 0.
        self.stable_since = None
        self.saturated_since = None

    @property
    def pair(self):
        return (self.settings.base_v + self.u / 2, self.settings.base_v - self.u / 2)

    def check_age(self, now, sample_t):
        if not math.isfinite(sample_t) or not 0 <= now - sample_t < self.settings.stale_s:
            raise PressureFault("압력 데이터 지연/시각 오류: 자동 보정을 해제하고 마지막 출력을 유지합니다.")

    def step(self, raw_a, raw_b, sample_t, now):
        self.check_age(now, sample_t)
        pa, pb = self.settings.pressures(raw_a, raw_b)
        dp = pa - pb
        if self.last_sample_t is not None and sample_t <= self.last_sample_t:
            return None  # Never integrate a duplicate or reordered sample.
        s = self.settings
        if self.last_sample_t is None:
            self.filtered_dp = dp
            self.reference = dp
            self.integral = self.u - dp / s.plant_kpa_per_v
            self.last_update_t = sample_t
            self.last_sample_t = sample_t
            return self._result(pa, pb, sample_t, False)
        dt_sample = sample_t - self.last_sample_t
        self.last_sample_t = sample_t
        # A brief excursion between output updates also breaks the stable dwell.
        if abs(s.target_kpa - dp) > s.tolerance_kpa:
            self.stable_since = None
        alpha = 1 if not s.filter_s else -math.expm1(-dt_sample / s.filter_s)
        self.filtered_dp += alpha * (dp - self.filtered_dp)
        dt = sample_t - self.last_update_t
        if dt + 1e-9 < s.update_s:
            return None
        self.last_update_t = sample_t
        # Valid samples can still have a gap. Do not turn that gap into a large step.
        dt = min(dt, s.stale_s)
        self.reference += _clip(s.target_kpa - self.reference,
                                -s.target_slew_kpa_s * dt, s.target_slew_kpa_s * dt)
        error = self.reference - self.filtered_dp
        if abs(error) <= s.tolerance_kpa:
            error = 0.
        feedforward = self.reference / s.plant_kpa_per_v
        proposed_i = self.integral + s.ki_v_per_kpa_s * error * dt
        requested = feedforward + s.kp_v_per_kpa * error + proposed_i
        limit = s.differential_limit_v
        low = max(-limit, self.u - s.output_slew_v_s * dt)
        high = min(limit, self.u + s.output_slew_v_s * dt)
        limited = _clip(requested, low, high)
        # Conditional integration at BOTH amplitude and slew limits, with unwinding.
        if (requested - limited) * error > 0:
            requested = feedforward + s.kp_v_per_kpa * error + self.integral
            limited = _clip(requested, low, high)
        else:
            self.integral = proposed_i
        self.u = limited
        saturated = abs(requested) > limit + 1e-9
        if saturated:
            if self.saturated_since is None:
                self.saturated_since = sample_t
            if sample_t - self.saturated_since >= s.saturation_s:
                raise PressureFault("차동 전압 한도에서 목표 달성 불가: 마지막 출력을 유지합니다.")
        else:
            self.saturated_since = None
        return self._result(pa, pb, sample_t, saturated)

    def _result(self, pa, pb, sample_t, saturated):
        s = self.settings
        within = abs(s.target_kpa - (pa - pb)) <= s.tolerance_kpa
        reached = abs(self.reference - s.target_kpa) < 1e-9
        if within and reached and not saturated:
            if self.stable_since is None:
                self.stable_since = sample_t
        else:
            self.stable_since = None
        stable = self.stable_since is not None and sample_t - self.stable_since >= s.settle_s
        state = "LIMITED" if saturated else "STABLE" if stable else "TRACKING" if reached else "RAMP"
        a, b = self.pair
        return dict(sample_monotonic_s=sample_t, pressure_a_kpa=pa, pressure_b_kpa=pb,
                    measured_dp_kpa=pa - pb, filtered_dp_kpa=self.filtered_dp,
                    target_dp_kpa=s.target_kpa, ramp_target_kpa=self.reference,
                    error_kpa=s.target_kpa - (pa - pb), ao0_v=a, ao1_v=b,
                    integral_v=self.integral, state=state, stable=stable,
                    saturated=saturated, sensor_source="ITV0050 nominal monitor + affine correction; accuracy unverified")
