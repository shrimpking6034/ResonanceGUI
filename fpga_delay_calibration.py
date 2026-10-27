"""Select the stable raw-error zero for the deployed SMR channel-A PLL.

The channel-A experiments at 29.38 and 39.32 kHz established that the
positive error-versus-delay crossing is the stable closed-loop branch.  The
stream is raw FPGA counts; no degree conversion or lock claim is made here.
"""
from __future__ import annotations

import numpy as np


class DelayCalibrationError(ValueError):
    def __init__(self, message, details):
        super().__init__(message)
        self.details = details


def local_zero_fit(x, y, index, noise_counts):
    """Fit up to eight independent point medians around a sign bracket.

    Raw-sample MAD is used only as a local response floor, never as the
    uncertainty of an adjacent-point difference or divided by sqrt(N).
    """
    lo=max(0,index-3); hi=min(len(x),index+5)
    xx=x[lo:hi]; yy=y[lo:hi]
    if len(xx)<5:
        return dict(accepted=False,reason='insufficient_local_points',points=len(xx))
    center=float(np.mean(xx)); dx=xx-center
    slope,intercept=np.polyfit(dx,yy,1)
    residual=yy-(slope*dx+intercept)
    sigma=float(np.sqrt(np.sum(residual**2)/(len(xx)-2)))
    slope_error=sigma/np.sqrt(np.sum(dx**2))
    total=float(np.sum((yy-np.mean(yy))**2))
    r2=1-float(np.sum(residual**2))/total if total>0 else 0.
    zero=center-intercept/slope if slope!=0 else center
    trend_span=float(slope*np.ptp(xx))
    required=max(1000.,4*float(noise_counts),8*sigma)
    step=float(np.median(np.diff(xx)))
    bracket_zero=x[index]-y[index]*(x[index+1]-x[index])/(y[index+1]-y[index])
    accepted=bool(slope>4*slope_error and r2>=.95 and trend_span>required and
                  xx[0]<=zero<=xx[-1] and abs(zero-bracket_zero)<=step)
    return dict(accepted=accepted,reason='accepted' if accepted else 'unresolved_local_fit',
                points=len(xx),start_index=lo,end_index=hi-1,zero_unwrapped_turns=float(zero),
                slope_counts_per_turn=float(slope),slope_standard_error=float(slope_error),
                residual_std_counts=sigma,r_squared=r2,trend_span_counts=trend_span,
                span_required_counts=required)


def fine_zero_diagnostics(delays, errors, noise_counts=0.):
    """Record sign changes separately from the noise/significance gates."""
    x=np.asarray(delays,dtype=float); y=np.asarray(errors,dtype=float)
    noise=float(noise_counts)
    if (x.ndim!=1 or len(x)<3 or x.shape!=y.shape or not np.all(np.isfinite(x)) or
            not np.all(np.isfinite(y)) or not np.all(np.diff(x)>0) or
            not np.isfinite(noise) or noise<0):
        raise ValueError("PLL delay 세밀 스캔 데이터가 부족하거나 유효하지 않습니다.")
    limit=max(1000.,4*noise)
    crossings=[dict(index=i,low_counts=float(y[i]),high_counts=float(y[i+1]),
                    rise_counts=float(y[i+1]-y[i]),pair_above_legacy_threshold=bool(y[i+1]-y[i]>limit),
                    fit=local_zero_fit(x,y,i,noise))
               for i in range(len(y)-1) if y[i]<=0<y[i+1]]
    for crossing in crossings: crossing['accepted']=crossing['fit']['accepted']
    span=float(np.ptp(y))
    reason=("low_span" if span<=max(1000.,4*noise) else "no_crossing" if not crossings else
            "unresolved_fit" if not any(c["accepted"] for c in crossings) else "accepted")
    return dict(reason=reason,delay_low_turns=float(x[0]),delay_high_turns=float(x[-1]),
                error_min_counts=float(np.min(y)),error_max_counts=float(np.max(y)),span_counts=span,
                noise_mad_counts=noise,span_required_counts=max(1000.,4*noise),rise_required_counts=limit,
                positive_crossings=crossings,negative_crossings=int(np.sum((y[:-1]>0)&(y[1:]<=0))),
                method='local linear fit of 5-8 point medians; positive slope, R2>=0.95, local span and residual gates')


def fine_zero_summary(report):
    rise=max((c["rise_counts"] for c in report["positive_crossings"]),default=0.)
    return (f"delay=[{report['delay_low_turns']:.6f}, {report['delay_high_turns']:.6f}] turn; "
            f"error=[{report['error_min_counts']:.0f}, {report['error_max_counts']:.0f}] counts; "
            f"noise MAD={report['noise_mad_counts']:.0f}; span={report['span_counts']:.0f} "
            f"(required>{report['span_required_counts']:.0f}); "
            f"positive crossings={len(report['positive_crossings'])}; "
            f"max rise={rise:.0f} (legacy pair threshold={report['rise_required_counts']:.0f}); "
            f"local fits accepted={sum(c['accepted'] for c in report['positive_crossings'])}")


def positive_error_zero(delays, errors, noise_counts=0.0):
    """Return (delay turns, span counts) from a uniform cyclic 0..1 scan.

    Raises ValueError when the selected error stream has no credible positive
    crossing; starting a closed loop with an arbitrary delay would rail it.
    """
    x = np.asarray(delays, dtype=float)
    y = np.asarray(errors, dtype=float)
    if len(x) < 8 or x.shape != y.shape or not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("PLL delay 보정 데이터가 부족하거나 유효하지 않습니다.")
    step = 1.0 / len(x)
    if not np.allclose(x, np.arange(len(x)) * step, atol=1e-9):
        raise ValueError("PLL delay 보정은 균일한 0..1 주기 스캔이 필요합니다.")
    span = float(np.max(y) - np.min(y))
    if span <= max(1000.0, 8.0 * float(noise_counts)):
        raise ValueError("원시 error의 delay 응답이 잡음과 구별되지 않습니다.")
    crossings = []
    for index in range(len(x)):
        next_index = (index + 1) % len(x)
        low, high = y[index], y[next_index]
        if low <= 0 < high:
            fraction = -low / (high - low)
            delay = (x[index] + fraction * step) % 1.0
            crossings.append((high - low, float(delay)))
    if not crossings:
        raise ValueError("양의 기울기 원시 error 영점을 찾지 못했습니다.")
    return max(crossings)[1], span


def refine_positive_error_zero(coarse_delay, delays, errors, noise_counts=0.0):
    """Fit a positive crossing inside one unwrapped measured interval.

    ``delays`` may extend beyond one turn at the cyclic boundary. Refuse a
    weak or missing crossing instead of falling back to the coarse estimate.
    """
    x = np.asarray(delays, dtype=float)
    y = np.asarray(errors, dtype=float)
    if (len(x) < 3 or x.shape != y.shape or not np.all(np.isfinite(x)) or
            not np.all(np.isfinite(y)) or not np.all(np.diff(x) > 0)):
        raise ValueError("PLL delay 세밀 스캔 데이터가 부족하거나 유효하지 않습니다.")
    report=fine_zero_diagnostics(x,y,noise_counts)
    span=report["span_counts"]
    messages={"low_span":"PLL delay 세밀 스캔 응답이 잡음과 구별되지 않습니다.",
              "no_crossing":"PLL delay 세밀 스캔: 음수→양수 영점이 없습니다.",
              "unresolved_fit":"PLL delay 세밀 스캔: 영점 주변 다점 기울기 검증 실패."}
    if report["reason"]!="accepted":
        raise DelayCalibrationError(messages[report["reason"]]+" "+fine_zero_summary(report),report)
    crossings = []
    for crossing in report['positive_crossings']:
        if crossing['accepted']:
            zero=crossing['fit']['zero_unwrapped_turns']
            distance = abs((zero - coarse_delay + 0.5) % 1.0 - 0.5)
            crossings.append((distance, zero % 1.0))
    if not crossings:
        raise ValueError("PLL delay 세밀 스캔에서 양의 기울기 영점을 재확인하지 못했습니다.")
    return min(crossings)[1], span
