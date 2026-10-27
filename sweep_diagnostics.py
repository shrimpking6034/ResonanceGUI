"""Observational sweep diagnostics; never changes the fitted signal."""
from pathlib import Path
import csv
import numpy as np

DIAGNOSTIC_KEYS = ("magnitude_mean", "coherence", "acquisition_s", "missing_packets",
                   "restart_packets", "duplicate_packets", "reordered_packets",
                   "local_dropped_batches", "diagnostic_flags")


def signal_diagnostics(samples, previous_magnitude=None):
    z = np.asarray(samples, complex)
    valid = np.isfinite(z.real) & np.isfinite(z.imag)
    z = z[valid]
    magnitude = float(np.mean(np.abs(z))) if len(z) else np.nan
    vector = float(abs(np.mean(z))) if len(z) else np.nan
    coherence = vector / magnitude if magnitude > 0 else np.nan
    # Flags are diagnostic hints, not automatic rejection criteria.
    flags = int(np.any(~valid)) * 8
    if coherence < .8:
        flags |= 1
    if previous_magnitude is not None and vector < .5 * previous_magnitude:
        flags |= 2
    return magnitude, coherence, flags


def save_diagnostics(path, data):
    """Write per-point diagnostics and bounded raw IQ in a sibling NPZ."""
    path = Path(path)
    keys = [k for k in DIAGNOSTIC_KEYS if k in data]
    if not keys:
        return
    with path.with_name(path.stem + '_diagnostics.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['# Flags', '1=low coherence; 2=drop vs previous point; 4=transport anomaly; 8=nonfinite samples'])
        w.writerow(['# Raw capture', 'first point plus suspicious points; max 64 points, first 8192 samples each; point_index is original acquisition index before filtering; sample index is not a hardware timestamp'])
        w.writerow(['Frequency_Hz'] + keys)
        w.writerows(zip(data['freqs'], *(data[k] for k in keys)))
    raw = {k: v for k, v in data.items() if k.startswith('raw_diag_')}
    if raw:
        np.savez_compressed(path.with_name(path.stem + '_diagnostic_iq.npz'), **raw)
