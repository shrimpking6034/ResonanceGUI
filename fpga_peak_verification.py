"""Local amplitude contrasts using freshly interleaved candidate references.

All limits are empirical resolution/stability criteria, not confidence levels.
Interpolation removes a local linear common drift only; repeated contrasts,
reference curvature and absolute drift limits remain independent checks.
"""
import numpy as np


PEAK_CHECK_ORDER = ("candidate", "left", "candidate", "right", "candidate",
                    "right", "candidate", "left", "candidate")


def interleaved_peak_report(measurements, quantum_counts, drift_limit_fraction):
    if len(measurements) != len(PEAK_CHECK_ORDER):
        raise ValueError("Incomplete interleaved peak check")
    if tuple(m["role"] for m in measurements) != PEAK_CHECK_ORDER:
        raise ValueError("Invalid interleaved peak order")
    t = np.array([m["amplitude_host_monotonic_s"] for m in measurements], dtype=float)
    a = np.array([m["amplitude_counts"] for m in measurements], dtype=float)
    u = np.array([m["amplitude_uncertainty_counts"] for m in measurements], dtype=float)
    if (not np.all(np.isfinite(t)) or not np.all(np.diff(t) > 0)
            or not np.all(np.isfinite(a)) or not np.all((a > 0) & (a < .98*(2**32-1)))
            or not np.all(np.isfinite(u)) or np.any(u < 0)
            or not np.isfinite(quantum_counts) or quantum_counts < 0
            or not np.isfinite(drift_limit_fraction) or drift_limit_fraction <= 0):
        raise ValueError("Invalid interleaved amplitude observations")
    centers = list(range(0, len(measurements), 2))
    repeats = []
    for first, last in zip(centers[:-1], centers[1:]):
        change = float(a[last]-a[first])
        # Keep the former 0.5..1% repeat limit, now between nearby references.
        limit = float(min(.01*a[first], max(.005*a[first], 4*max(u[first], u[last]))))
        repeats.append(dict(first_index=first, last_index=last, change_counts=change,
                            limit_counts=limit, accepted=bool(abs(change) <= limit)))
    curvature = []
    for first, middle, last in zip(centers[:-2], centers[1:-1], centers[2:]):
        w = (t[middle]-t[first])/(t[last]-t[first])
        curvature.append(float(abs(a[middle]-((1-w)*a[first]+w*a[last]))))
    nonlinearity = max(curvature, default=0.)
    center_span = float(np.ptp(a[centers]))
    drift_limit = float(drift_limit_fraction*a[0])
    comparisons = []
    for index in (1, 3, 5, 7):
        before, after = index-1, index+1
        weight = float((t[index]-t[before])/(t[after]-t[before]))
        reference = float((1-weight)*a[before]+weight*a[after])
        contrast = reference-float(a[index])
        limit = float(max(1.5*quantum_counts, 3*max(u[before],u[index],u[after]),
                          2*nonlinearity, np.finfo(float).eps))
        comparisons.append(dict(side=measurements[index]["role"], point_index=index,
            candidate_before_index=before, candidate_after_index=after,
            interpolation_weight=weight, candidate_reference_counts=reference,
            edge_amplitude_counts=float(a[index]), contrast_counts=contrast,
            contrast_fraction=contrast/reference, required_contrast_counts=limit,
            accepted=bool(contrast > limit)))
    # Compare repeated relative contrasts after returning each to the scale of
    # its own candidate. Common amplitude drift must not authorize a shape change.
    contrast_repeats = []
    for side in ("left", "right"):
        first, last = [c for c in comparisons if c["side"] == side]
        change = abs(last["contrast_fraction"]-first["contrast_fraction"])
        limit = (first["required_contrast_counts"]/first["candidate_reference_counts"] +
                 last["required_contrast_counts"]/last["candidate_reference_counts"])
        contrast_repeats.append(dict(side=side, change_fraction=change, limit_fraction=limit,
                                     accepted=bool(change <= limit)))
    reasons = []
    if any(not r["accepted"] for r in repeats):
        reasons.append("candidate_repeat_mismatch")
    if center_span > drift_limit:
        reasons.append("reference_drift_exceeded")
    if any(not c["accepted"] for c in comparisons):
        reasons.append("candidate_not_above_both_edges")
    if any(not r["accepted"] for r in contrast_repeats):
        reasons.append("contrast_repeat_mismatch")
    return dict(method="interleaved_candidate_edge_contrasts", accepted=not reasons,
                failure_reasons=reasons, candidate_repeats=repeats, comparisons=comparisons,
                contrast_repeats=contrast_repeats, reference_nonlinearity_counts=nonlinearity,
                reference_span_counts=center_span, reference_span_limit_counts=drift_limit,
                magnitude_quantum_counts=float(quantum_counts),
                note="Host observation times; linear interpolation; empirical limits, not confidence intervals")
