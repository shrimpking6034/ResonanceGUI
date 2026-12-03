"""Publication-style overview and detail of the 2026-10-02 NIST raw trace.

This visualizes a selected positive excursion; it does not identify a particle.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "기본연구/파티클/raw_20261002_182703_0d89fe9e_NIST170um.csv"
OUT = ROOT / "outputs/weekly_report_20260928_20261004_assets"
OUT.mkdir(parents=True, exist_ok=True)

EVENT_START = 9.8381811
EVENT_END = 9.9936060
DETAIL_START = 9.70
DETAIL_END = 10.12


def extrema_preserving_indices(x, y, bin_width_s=0.015):
    """Keep the first, minimum, maximum and last sample from each time bin."""
    bins = np.floor((x - x[0]) / bin_width_s).astype(np.int64)
    boundaries = np.r_[0, np.flatnonzero(np.diff(bins)) + 1, len(x)]
    keep = []
    for a, b in zip(boundaries[:-1], boundaries[1:]):
        block = y[a:b]
        keep.extend((a, a + int(np.argmin(block)), a + int(np.argmax(block)), b - 1))
    return np.unique(keep)


def save_all(fig, stem):
    for extension in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"{stem}.{extension}", dpi=230,
                    bbox_inches="tight", facecolor="white")
    plt.close(fig)


data = pd.read_csv(SOURCE, comment="#", usecols=["Time_s", "Frequency_Hz"])
t = data.Time_s.to_numpy(dtype=float)
f = data.Frequency_Hz.to_numpy(dtype=float)
assert np.isfinite(t).all() and np.isfinite(f).all() and np.all(np.diff(t) > 0)
assert t[0] <= EVENT_START < EVENT_END <= t[-1]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 1.0, "pdf.fonttype": 42, "svg.fonttype": "none",
})

# Wide, entire-record plot. The reduction never averages away short excursions.
idx = extrema_preserving_indices(t, f)
fig, ax = plt.subplots(figsize=(12.4, 4.8), layout="constrained")
ax.plot(t[idx], f[idx], color="#587489", lw=0.65, label="Raw frequency")
ax.axvspan(EVENT_START, EVENT_END, color="#e7a868", alpha=0.42, lw=0)
ax.axvline((EVENT_START + EVENT_END) / 2, color="#bf5f2e", lw=1.3,
           ls="--", label="Selected interval (9.84–9.99 s)")
ax.set(xlim=(float(t[0]), float(t[-1])), xlabel="Time (s)",
       ylabel="Frequency (Hz)", title="NIST standard particle trial | full frequency trace")
ax.ticklabel_format(axis="y", style="plain", useOffset=False)
ax.grid(color="#dce1e6", lw=0.7, alpha=0.8)
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="upper right")
save_all(fig, "nist170_full_frequency_wide")

# Near-square detail, using the SG setting previously employed for MIT-style
# visual review. The cubic baseline is fitted only to event-free shoulders.
detail = (t >= DETAIL_START) & (t <= DETAIL_END)
td, fd = t[detail], f[detail]
sg = savgol_filter(fd, 27, 4, mode="interp")
shoulders = ((td >= 9.70) & (td <= 9.825)) | ((td >= 10.015) & (td <= 10.12))
keep = shoulders.copy()
origin = (EVENT_START + EVENT_END) / 2
for _ in range(4):
    coef = np.polyfit(td[keep] - origin, fd[keep], 3)
    baseline = np.polyval(coef, td - origin)
    residuals = fd[shoulders] - baseline[shoulders]
    center = np.median(residuals)
    sigma = 1.4826 * np.median(np.abs(residuals - center))
    keep = shoulders & (np.abs(fd - baseline - center) < max(4 * sigma, 0.5))
assert keep.sum() > 100
baseline = np.polyval(coef, td - origin)

fig, ax = plt.subplots(figsize=(7, 7), layout="constrained")
ax.axvspan(EVENT_START, EVENT_END, color="#f6ddc2", alpha=0.72, lw=0,
           label="Selected interval")
ax.plot(td, fd, color="#818b94", lw=0.75, label="Raw", zorder=1)
ax.plot(td, sg, color="#df7c24", lw=1.7,
        label="SG (order 4, 27 samples)", zorder=2)
ax.plot(td, baseline, color="#2d3439", lw=1.15, ls="--",
        label="Cubic shoulder baseline", zorder=3)
ax.set(xlim=(DETAIL_START, DETAIL_END), xlabel="Time (s)",
       ylabel="Frequency (Hz)",
       title="NIST standard particle trial | selected interval")
ax.set_box_aspect(1)
ax.ticklabel_format(axis="y", style="plain", useOffset=False)
ax.grid(color="#dce1e6", lw=0.7, alpha=0.8)
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="upper left", fontsize=9)
save_all(fig, "nist170_selected_interval_square")

print(f"source samples: {len(t)}; plotted overview samples: {len(idx)}")
print(f"selected interval: {EVENT_START:.7f} to {EVENT_END:.7f} s")
print(f"selected maximum: {f[(t >= EVENT_START) & (t <= EVENT_END)].max():.3f} Hz")
print(f"output: {OUT}")
