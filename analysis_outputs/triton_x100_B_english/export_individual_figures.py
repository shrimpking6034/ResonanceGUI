"""Export English-only standalone figures for run B (2026-11-06 18:08:47)."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Text
from matplotlib.ticker import MaxNLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from resonance_fit import model_response

OUT = Path(__file__).resolve().parent
SOURCE = ROOT / "기본연구202611" / "auto_sweep_20261106_180847_685493"
PNG, SVG, PREVIEW = OUT / "png", OUT / "svg", OUT / "previews"
ORANGE, NAVY, GRAY = "#D55E00", "#18334F", "#637083"
MODES = range(8, 14)
RECORDS = {}
CHECKS = []


def read_npz(path):
    with np.load(path) as data:
        return {key: data[key].copy() for key in data.files}


def load_records():
    session = json.loads((SOURCE / "session.json").read_text(encoding="utf-8-sig"))
    with (SOURCE / "summary.csv").open(encoding="utf-8-sig", newline="") as file:
        summary = {int(row["mode"]): row for row in csv.DictReader(file)}
    for r in session["records"]:
        mode = r["mode"]
        assert r["fit_accepted"] and r["status"] == "complete"
        fine = read_npz(SOURCE / f"mode_{mode:02d}_fine.npz")
        coarse = read_npz(SOURCE / f"mode_{mode:02d}_coarse.npz")
        fit_saved = read_npz(SOURCE / f"mode_{mode:02d}_fit.npz")
        fit = r["fit"]
        center = float(np.mean(fine["freqs"]))
        z = model_response(fine["freqs"], fit["parameters"], center, fit.get("resonance_sign", 1))
        assert np.allclose(fit_saved["freqs"], fine["freqs"], rtol=0, atol=1e-6)
        assert np.allclose(abs(z), fit_saved["R"], rtol=1e-9)
        assert np.allclose(np.exp(1j*np.angle(z)), np.exp(1j*np.deg2rad(fit_saved["theta"])), atol=1e-9)
        assert np.isclose(r["q"], float(summary[mode]["q"]), rtol=1e-12)
        assert np.isclose(fit["linewidth_hz"], r["f0_hz"]/r["q"], rtol=1e-12)
        for raw in (fine, coarse):
            assert np.all(np.diff(raw["freqs"]) > 0)
            assert np.all(np.isfinite(raw["R"]))
            assert np.allclose(raw["R"], np.hypot(raw["X"], raw["Y"]), rtol=1e-12)
        grid = np.linspace(fine["freqs"].min(), fine["freqs"].max(), 2200)
        z_grid = model_response(grid, fit["parameters"], center, fit.get("resonance_sign", 1))
        raw_phase = np.rad2deg(np.unwrap(np.deg2rad(fine["theta"])))
        fit_phase = np.rad2deg(np.unwrap(np.angle(z_grid)))
        fit_phase += 360*round((np.median(raw_phase)-np.median(fit_phase))/360)
        RECORDS[mode] = dict(record=r, fine=fine, coarse=coarse, grid=grid, z=z_grid,
                             raw_phase=raw_phase, fit_phase=fit_phase)
        CHECKS.append(dict(mode=mode, saved_fit_amplitude_and_phase_match=True,
                           summary_q_matches=True, linewidth_matches_f0_over_q=True))


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 17,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#98A4B2", "axes.linewidth": 1,
        "text.color": NAVY, "axes.labelcolor": NAVY,
        "xtick.color": GRAY, "ytick.color": GRAY,
        "grid.color": "#DFE5ED", "grid.linewidth": .8,
        "legend.frameon": False, "svg.fonttype": "path",
        "axes.unicode_minus": False, "mathtext.fontset": "dejavusans",
        "savefig.facecolor": "white",
    })


def canvas(mode, title):
    fig = plt.figure(figsize=(14, 9), facecolor="white")
    fig.suptitle(f"Mode {mode} | {title}", x=.105, y=.955, ha="left",
                 fontsize=28, fontweight="bold")
    ax = fig.add_axes([.105, .13, .845, .66])
    ax.grid(axis="y", zorder=0)
    ax.tick_params(labelsize=16, length=5, direction="out")
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.set_xlabel("Frequency (kHz)", fontsize=20, labelpad=12)
    return fig, ax


def frequency_lines(ax, r, low, high):
    ax.axvline(r["f0_hz"]/1000, color=GRAY, lw=1.4, ls=":", label="Fitted resonance frequency")
    theory = r["theory_hz"]/1000
    if low <= theory <= high:
        ax.axvline(theory, color="#9099A4", lw=1.4, ls="-.", label="Theoretical frequency")


def legend(fig, ax, columns=2):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="center", bbox_to_anchor=(.53, .86),
               ncol=columns, fontsize=12.5, columnspacing=2, handlelength=3)


def save(fig, stem):
    # Keep only English titles, axis labels, legends, and numeric axis ticks.
    fig.canvas.draw()
    allowed = {fig._suptitle}
    legends = list(fig.legends)
    for ax in fig.axes:
        assert not ax.texts, "Free text and annotations are not permitted."
        allowed.update((ax.title, ax.xaxis.label, ax.yaxis.label,
                        ax.xaxis.get_offset_text(), ax.yaxis.get_offset_text()))
        allowed.update(ax.get_xticklabels(which="both"))
        allowed.update(ax.get_yticklabels(which="both"))
        if ax.get_legend() is not None:
            legends.append(ax.get_legend())
    for item in legends:
        allowed.update(item.get_texts())
        allowed.add(item.get_title())
    for text in fig.findobj(Text):
        if text.get_visible() and text.get_text().strip():
            assert text in allowed, f"Unexpected figure text: {text.get_text()}"
            assert text.get_text().isascii(), f"Non-English figure text: {text.get_text()}"
    fig.savefig(PNG / f"{stem}.png", dpi=300)
    fig.savefig(SVG / f"{stem}.svg")
    fig.savefig(PREVIEW / f"{stem}.png", dpi=95)
    plt.close(fig)


def export_sweep(mode):
    data = RECORDS[mode]
    r, coarse, fine = data["record"], data["coarse"], data["fine"]
    fig, ax = canvas(mode, "Frequency Sweep")
    ax.plot(coarse["freqs"]/1000, coarse["R"]/1e6, color=ORANGE, lw=1.8,
            alpha=.45, label="Coarse sweep")
    ax.plot(fine["freqs"]/1000, fine["R"]/1e6, color=ORANGE, lw=1.8, label="Fine sweep")
    ax.plot(data["grid"]/1000, abs(data["z"])/1e6, color=NAVY, lw=2.5, ls="--", label="Complex fit")
    low = min(coarse["freqs"].min(), fine["freqs"].min())/1000
    high = max(coarse["freqs"].max(), fine["freqs"].max())/1000
    frequency_lines(ax, r, low, high)
    ax.set_xlim(low, high)
    ax.set_ylim(0, max(np.max(coarse["R"]), np.max(fine["R"]))/1e6*1.1)
    ax.set_ylabel(r"Amplitude ($10^6$ counts)", fontsize=20, labelpad=12)
    legend(fig, ax, columns=3)
    save(fig, f"B_mode_{mode:02d}_sweep")


def export_detail(mode, phase=False):
    data = RECORDS[mode]
    r, fine = data["record"], data["fine"]
    fig, ax = canvas(mode, "Resonance Phase" if phase else "Resonance Amplitude")
    y = data["raw_phase"] if phase else fine["R"]/1e6
    model = data["fit_phase"] if phase else abs(data["z"])/1e6
    ax.plot(fine["freqs"]/1000, y, color=ORANGE, lw=1.6,
            marker="o", ms=5, mfc="white", mew=1.1,
            markevery=max(1, len(y)//125), label="Measured (fine sweep)")
    ax.plot(data["grid"]/1000, model, color=NAVY, ls="--", lw=2.6, label="Complex fit")
    low, high = fine["freqs"].min()/1000, fine["freqs"].max()/1000
    frequency_lines(ax, r, low, high)
    ax.set_xlim(low, high)
    ax.set_ylabel("Unwrapped phase (deg)" if phase else r"Amplitude ($10^6$ counts)", fontsize=20, labelpad=12)
    legend(fig, ax)
    save(fig, f"B_mode_{mode:02d}_{'phase' if phase else 'amplitude'}")


def export_q():
    fig = plt.figure(figsize=(14, 9), facecolor="white")
    fig.suptitle("Run B | Quality Factor by Mode", x=.105, y=.955, ha="left",
                 fontsize=28, fontweight="bold")
    ax = fig.add_axes([.105, .13, .845, .72])
    ax.grid(axis="y", zorder=0)
    modes = list(MODES)
    q = [RECORDS[m]["record"]["q"] for m in modes]
    error = [RECORDS[m]["record"]["fit"]["q_std"] for m in modes]
    ax.errorbar(modes, q, yerr=error, fmt="s", color=ORANGE, ms=10, capsize=5,
                elinewidth=1.7, label="Complex-fit Q (fit standard error)", zorder=3)
    ax.set_xticks(modes)
    ax.set_xlim(7.5, 13.5)
    ax.set_ylim(0, 345)
    ax.set_xlabel("Theoretical mode number", fontsize=20, labelpad=12)
    ax.set_ylabel("Quality factor, Q", fontsize=20, labelpad=12)
    ax.tick_params(labelsize=17, length=5)
    ax.legend(fontsize=13.5, loc="upper right")
    save(fig, "B_quality_factor_by_mode")


def export_metadata():
    fields = ["mode", "theoretical_frequency_hz", "fitted_resonance_hz", "q", "q_fit_standard_error",
              "linewidth_hz", "complex_r_squared", "note"]
    with (OUT / "B_Q_summary.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for mode, data in RECORDS.items():
            r = data["record"]
            writer.writerow(dict(mode=mode, theoretical_frequency_hz=r["theory_hz"],
                                 fitted_resonance_hz=r["f0_hz"], q=r["q"],
                                 q_fit_standard_error=r["fit"]["q_std"],
                                 linewidth_hz=r["fit"]["linewidth_hz"],
                                 complex_r_squared=r["fit_quality"]["complex_r_squared"],
                                 note="Complex-fit Q; two-sided amplitude -3 dB crossings not detected" if mode == 13 else ""))
    text = """Run B: DI water + Triton X-100
Measurement start: 06 Nov 2026, 18:08:47 KST
Source: auto_sweep_20261106_180847_685493

19 independent charts, each provided as a 300 dpi PNG and a vector SVG:
- B_mode_08_sweep through B_mode_13_sweep: full frequency sweeps.
- B_mode_08_amplitude through B_mode_13_amplitude: fine-sweep resonance amplitude.
- B_mode_08_phase through B_mode_13_phase: fine-sweep unwrapped phase.
- B_quality_factor_by_mode: quality factors for modes 8-13.

Chart text is limited to English titles, axis labels and legends.
Numeric axis ticks are retained. Subtitles, statistics, value annotations,
footnotes and all other free text are omitted from the charts.
PNG dimensions: 4200 x 2700 pixels. SVG contains vector curves and outlined fonts.
Raw amplitude is in counts, without voltage/displacement calibration.

Only the accepted saved complex fits were used; the data were not refitted.
Q and the model linewidth obey linewidth = f0 / Q.
Uncertainties and error bars are internal fit standard errors, not total
measurement uncertainty. Repeated-measurement variability and model error
are not included. Mode assignments are theoretical sweep assignments.

Mode 13: the two-sided amplitude -3 dB crossings were not detected.
Its Q is based on the accepted complex fit, not a direct -3 dB estimate.

Drive amplitude fraction: 0.7. Theoretical inputs: L = 51 mm, E = 197 GPa.
The Triton X-100 concentration is not recorded in the source metadata.

To regenerate from the original project:
python analysis_outputs/triton_x100_B_english/export_individual_figures.py
Requirements: NumPy, SciPy, Matplotlib and the project resonance_fit.py.
"""
    (OUT / "README.txt").write_text(text, encoding="utf-8")
    files = [SOURCE / name for name in ("session.json", "settings.json", "summary.csv")]
    for mode in MODES:
        files.extend(SOURCE / f"mode_{mode:02d}_{stage}.npz" for stage in ("coarse", "fine", "fit"))
    sources = [{"file": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in files]
    (OUT / "verification.json").write_text(json.dumps({"run": "B", "checks": CHECKS,
           "source_files": sources, "chart_count": 19, "png_dpi": 300,
           "chart_text_policy": "English titles, axis labels, legends and numeric axis ticks only",
           "chart_text_policy_checked": True}, indent=2), encoding="utf-8")


def package():
    archive = OUT / "B_individual_graphs_English.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for directory in (PNG, SVG):
            for path in sorted(directory.iterdir()):
                z.write(path, directory.name + "/" + path.name)
        for name in ("B_Q_summary.csv", "README.txt", "verification.json", "export_individual_figures.py"):
            z.write(OUT/name, name)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert len(z.namelist()) == 42


def main():
    for directory in (OUT, PNG, SVG, PREVIEW):
        directory.mkdir(parents=True, exist_ok=True)
    load_records()
    style()
    for mode in MODES:
        export_sweep(mode)
        export_detail(mode)
        export_detail(mode, phase=True)
        print(f"Exported mode {mode}: sweep, amplitude, phase", flush=True)
    export_q()
    export_metadata()
    package()
    print("Complete: 19 PNG + 19 SVG; titles, axis labels, legends and ticks only; saved fits verified.", flush=True)


if __name__ == "__main__":
    main()
