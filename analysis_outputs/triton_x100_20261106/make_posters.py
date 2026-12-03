"""Export reproducible poster figures from the two saved Triton X-100 sweeps.

Uses the accepted, saved complex fits; does not invent Q for missing results.
Run from any directory with the project's NumPy/SciPy/Matplotlib environment.
"""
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
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from resonance_fit import model_response, detect_resonance_peaks

OUT = Path(__file__).resolve().parent
FIGS = OUT / "figures"
PREVIEWS = OUT / "previews"
PDFS = ROOT / "output" / "pdf" / "triton_x100_20261106"
MODES = list(range(8, 14))
NAVY, GRAY, GRID = "#182b45", "#596574", "#e2e7ed"
SPECS = {
    "A": ("auto_sweep_20261106_151637_341384", "15:16:37", "#0072B2", "o"),
    "B": ("auto_sweep_20261106_180847_685493", "18:08:47", "#D55E00", "s"),
}
RUNS = {}
VERIFICATION = []


def load_data():
    for label, (folder, time, color, marker) in SPECS.items():
        directory = ROOT / "기본연구202611" / folder
        session = json.loads((directory / "session.json").read_text(encoding="utf-8-sig"))
        settings = json.loads((directory / "settings.json").read_text(encoding="utf-8-sig"))
        with (directory / "summary.csv").open(encoding="utf-8-sig", newline="") as stream:
            summary = {int(row["mode"]): row for row in csv.DictReader(stream)}
        run = dict(directory=directory, time=time, color=color, marker=marker,
                   settings=settings, session=session, records={})
        for record in session["records"]:
            mode = record["mode"]
            entry = dict(record=record, stages={})
            for stage in record["stages"]:
                path = directory / (stage["file"] + ".npz")
                with np.load(path) as saved:
                    data = {key: saved[key].copy() for key in saved.files}
                assert np.all(np.diff(data["freqs"]) > 0), path
                assert all(np.all(np.isfinite(data[key])) for key in ("freqs", "R", "X", "Y")), path
                assert np.allclose(data["R"], np.hypot(data["X"], data["Y"]), rtol=1e-12), path
                data["stage_info"] = stage
                entry["stages"][stage["stage"]] = data
            if accepted(record):
                fit = record["fit"]
                raw = entry["stages"]["fine"]
                with np.load(directory / f"mode_{mode:02d}_fit.npz") as saved:
                    assert np.allclose(saved["freqs"], raw["freqs"], rtol=0, atol=1e-6)
                    z = complex_fit(raw["freqs"], fit, raw)
                    assert np.allclose(np.abs(z), saved["R"], rtol=1e-9)
                    assert np.allclose(np.exp(1j * np.angle(z)),
                                       np.exp(1j * np.deg2rad(saved["theta"])), atol=1e-9)
                assert np.isclose(record["q"], float(summary[mode]["q"]), rtol=1e-12)
                assert np.isclose(record["q"], np.exp(fit["parameters"][1]), rtol=1e-12)
                assert np.isclose(fit["linewidth_hz"], record["f0_hz"] / record["q"], rtol=1e-12)
                measured = raw["X"] + 1j * raw["Y"]
                r_squared = 1 - np.sum(abs(z-measured)**2) / np.sum(abs(measured-measured.mean())**2)
                assert np.isclose(r_squared, record["fit_quality"]["complex_r_squared"], atol=1e-12)
                entry["fit_grid"] = np.linspace(raw["freqs"].min(), raw["freqs"].max(), 2000)
                entry["fit_z"] = complex_fit(entry["fit_grid"], fit, raw)
                VERIFICATION.append(dict(run=label, mode=mode, saved_fit_matches=True,
                                         summary_q_matches=True, q_linewidth_matches=True,
                                         complex_r_squared=float(r_squared)))
            run["records"][mode] = entry
        RUNS[label] = run
    # The stopped run has a complete initial mode-12 sweep, but its retry is partial.
    a12 = RUNS["A"]["records"][12]
    assert a12["record"]["status"] == "stopped"
    coarse = a12["stages"]["coarse"]
    peaks, _, _, _ = detect_resonance_peaks(coarse["freqs"], coarse["R"])
    assert len(peaks) == 0
    assert len(a12["stages"]["coarse_retry"]["freqs"]) == 860
    assert RUNS["A"]["records"][13]["stages"] == {}


def accepted(record):
    return bool(record.get("fit_accepted") and record.get("status") == "complete")


def complex_fit(freqs, fit, raw):
    return model_response(freqs, fit["parameters"], float(np.mean(raw["freqs"])),
                          fit.get("resonance_sign", 1))


def q_mark(label, mode):
    return "†" if (label, mode) == ("A", 11) else "*" if (label, mode) == ("B", 13) else ""


def status_text(label, mode, short=False):
    r = RUNS[label]["records"][mode]["record"]
    if accepted(r):
        return "피크 검출 / 피팅 채택"
    return {
        "ambiguous": "피크 확정 못함 (후보 중복)",
        "not_found": "피크 못 찾음 (재측정 포함)",
        "stopped": "초기 피크 못 찾음 / 재측정 중단" if not short else "초기 미검출 / 중단",
        "pending": "미측정",
    }.get(r["status"], r["status"])


def q_text(label, mode, uncertainty=False):
    r = RUNS[label]["records"][mode]["record"]
    if not accepted(r):
        return status_text(label, mode, short=True)
    if uncertainty:
        return f"Q = {r['q']:.2f} ± {r['fit']['q_std']:.2f}{q_mark(label, mode)}"
    return f"Q = {r['q']:.1f}{q_mark(label, mode)}"


def setup_style():
    for name in ("malgun.ttf", "malgunbd.ttf"):
        path = Path("C:/Windows/Fonts") / name
        if path.exists():
            font_manager.fontManager.addfont(str(path))
    plt.rcParams.update({
        "font.family": ["Malgun Gothic", "DejaVu Sans"], "font.size": 13,
        "axes.unicode_minus": False, "axes.spines.top": False,
        "axes.spines.right": False, "axes.labelcolor": NAVY,
        "text.color": NAVY, "xtick.color": GRAY, "ytick.color": GRAY,
        "axes.edgecolor": "#9aa5b2", "axes.linewidth": .8,
        "grid.color": GRID, "grid.linewidth": .65,
        "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
        "svg.fonttype": "path", "savefig.facecolor": "white",
        "mathtext.fontset": "dejavusans",
    })


def clean(ax, fontsize=12):
    ax.grid(axis="y", zorder=0)
    ax.tick_params(labelsize=fontsize, length=4, direction="out")
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_locator(MaxNLocator(4))


def limits(mode):
    plans = [next(p for p in run["settings"]["plans"] if p["mode"] == mode)
             for run in RUNS.values()]
    return min(p["low"] for p in plans) / 1000, max(p["high"] for p in plans) / 1000


def plot_survey(ax, label, mode, theory=True, candidates=False):
    run, entry = RUNS[label], RUNS[label]["records"][mode]
    color = run["color"]
    for stage, data in entry["stages"].items():
        if stage == "fine":
            ax.plot(data["freqs"] / 1000, data["R"] / 1e6, color=color, lw=1.5, alpha=.85)
        else:
            retry = "retry" in stage
            ax.plot(data["freqs"] / 1000, data["R"] / 1e6, color=color,
                    lw=1.1, alpha=.65 if retry else .36, ls=":" if retry else "-")
    if accepted(entry["record"]):
        ax.plot(entry["fit_grid"] / 1000, abs(entry["fit_z"]) / 1e6,
                color=color, lw=2.1, ls="--")
    if theory:
        ax.axvline(entry["record"]["theory_hz"] / 1000, color=color,
                   lw=1, alpha=.7, ls=(0, (2, 4)), zorder=0)
    if candidates and entry["record"]["status"] == "ambiguous":
        coarse = entry["stages"]["coarse"]
        for candidate in entry["record"].get("candidates", [])[:2]:
            f = candidate["frequency_hz"]
            amplitude = np.interp(f, coarse["freqs"], coarse["R"])
            ax.plot(f / 1000, amplitude / 1e6, "v", color=color, ms=8, mfc="white")


def save_figure(fig, stem, preview=True):
    fig.savefig(FIGS / f"{stem}.png", dpi=300)
    fig.savefig(FIGS / f"{stem}.svg")
    if preview:
        fig.savefig(PREVIEWS / f"{stem}.png", dpi=100)


def legend_handles():
    return [
        Line2D([], [], color=RUNS["A"]["color"], lw=2.5, label="A | 15:16:37"),
        Line2D([], [], color=RUNS["B"]["color"], lw=2.5, label="B | 18:08:47"),
        Line2D([], [], color=GRAY, lw=1, alpha=.5, label="초기 / 재측정 스윕"),
        Line2D([], [], color=GRAY, lw=1.7, label="정밀 측정"),
        Line2D([], [], color=GRAY, lw=2, ls="--", label="저장된 복소 피팅"),
        Line2D([], [], color=GRAY, lw=1, ls=(0, (2, 4)), label="이론 주파수"),
    ]


def q_plot(ax, fontsize=13, show_missing=True):
    for label, offset in (("A", -.11), ("B", .11)):
        run = RUNS[label]
        for mode in MODES:
            r = run["records"][mode]["record"]
            if accepted(r):
                ax.errorbar(mode + offset, r["q"], yerr=r["fit"]["q_std"],
                            marker=run["marker"], ms=8.5, color=run["color"],
                            elinewidth=1.4, capsize=3, ls="none", zorder=4)
                ax.annotate(f"{r['q']:.1f}{q_mark(label, mode)}", (mode + offset, r["q"]),
                            xytext=(-9 if label == "A" else 10, 10),
                            textcoords="offset points", ha="right" if label == "A" else "left",
                            fontsize=fontsize, color=run["color"])
            elif show_missing:
                labels = {9: "후보 중복", 10: "미검출", 12: "중단", 13: "미측정"}
                ax.annotate(labels.get(mode, "결과 없음"), (mode + offset, 0),
                            xytext=(0, -35), textcoords="offset points", ha="center",
                            fontsize=max(10, fontsize-2), color=run["color"])
    clean(ax, fontsize)
    ax.set_xticks(MODES)
    ax.set_xlim(7.45, 13.65)
    ax.set_ylim(0, 340)
    ax.set_ylabel("Quality factor, Q", fontsize=fontsize+1)
    ax.set_xlabel("이론상 차수", fontsize=fontsize+1, labelpad=39 if show_missing else 10)
    ax.legend(handles=[Line2D([], [], color=r["color"], marker=r["marker"], ls="none", label=l)
                       for l, r in RUNS.items()], loc="upper right", ncol=2, fontsize=fontsize)


def make_overview():
    fig = plt.figure(figsize=(594/25.4, 420/25.4), facecolor="white")
    fig.add_artist(Rectangle((0, .895), 1, .105, transform=fig.transFigure, color=NAVY, zorder=-1))
    fig.text(.045, .957, "DI water + Triton X-100", color="white", fontsize=34, weight="bold")
    fig.text(.045, .918, "이론상 8-13차 주파수 스윕 | 공진 응답과 Q 비교", color="#dce6f2", fontsize=21)
    fig.text(.955, .948, "2026.11.06", ha="right", fontsize=18, color="white")
    fig.text(.045, .871, "A  15:16:37   |   구동 0.3   |   이론 설정 L = 52 mm, E = 193 GPa",
             fontsize=15, color=RUNS["A"]["color"], weight="bold")
    fig.text(.505, .871, "B  18:08:47   |   구동 0.7   |   이론 설정 L = 51 mm, E = 197 GPa",
             fontsize=15, color=RUNS["B"]["color"], weight="bold")
    fig.legend(handles=legend_handles(), loc="center left", bbox_to_anchor=(.04, .837),
               ncol=6, fontsize=12.5, handlelength=2.8, columnspacing=1.7)
    for i, mode in enumerate(MODES):
        col, row = i % 3, i // 3
        ax = fig.add_axes([.065 + col*.317, .603 - row*.245, .266, .169])
        for label in RUNS:
            plot_survey(ax, label, mode, candidates=True)
        clean(ax, 12)
        ax.set_xlim(*limits(mode))
        ymax = max((float(np.max(d["R"]))/1e6 for run in RUNS.values()
                    for d in run["records"][mode]["stages"].values()), default=1)
        ax.set_ylim(0, ymax*1.52)
        ax.set_title(f"{chr(97+i)}   {mode}차", loc="left", fontsize=19, weight="bold", pad=10)
        ax.set_ylabel("Amplitude (10⁶ counts)", fontsize=12)
        ax.set_xlabel("Frequency (kHz)", fontsize=12)
        for n, label in enumerate(RUNS):
            text = f"{label}: {q_text(label, mode)}"
            ax.text(.025, .94-n*.145, text, transform=ax.transAxes, va="top",
                    color=RUNS[label]["color"], fontsize=12.7, weight="bold")
    fig.text(.065, .295, "g   Q값 비교", fontsize=20, weight="bold")
    axq = fig.add_axes([.065, .137, .378, .13])
    q_plot(axq, fontsize=12)
    fig.text(.515, .295, "h   같은 차수의 비교", fontsize=20, weight="bold")
    axt = fig.add_axes([.515, .117, .44, .158])
    axt.axis("off")
    rows = []
    for mode in MODES:
        ra, rb = [RUNS[label]["records"][mode]["record"] for label in RUNS]
        both = accepted(ra) and accepted(rb)
        rows.append([str(mode), f"{ra['q']:.1f}{q_mark('A', mode)}" if accepted(ra) else "-",
                     f"{rb['q']:.1f}{q_mark('B', mode)}", f"{rb['q']/ra['q']:.3f}" if both else "-",
                     f"+{100*(rb['q']/ra['q']-1):.1f}" if both else "-",
                     "피팅 채택" if accepted(ra) else status_text("A", mode, short=True)])
    table = axt.table(cellText=rows, colLabels=["차수", "A Q", "B Q", "B/A", "ΔQ (%)", "A 상태"],
                      cellLoc="center", colWidths=[.08, .13, .13, .13, .14, .39], bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        if row == 0:
            cell.set_facecolor(NAVY)
            cell.get_text().set_color("white")
            cell.get_text().set_weight("bold")
        else:
            cell.set_facecolor("#edf2f7" if row % 2 else "#f7f9fb")
            if col in (1, 2):
                cell.get_text().set_color(RUNS["A" if col == 1 else "B"]["color"])
    notes = [
        "Q는 저장된 복소 2차 공진 피팅값이며 Δf = f₀/Q. 오차막대는 피팅 내부 표준오차로, 반복 측정·모델 오차는 포함하지 않음.",
        "† A 11차: 복소 R² = 0.843으로 형상 불일치 주의.  * B 13차: 진폭 -3 dB 양쪽 교차 미확인, 복소 피팅 기반 Q.",
        "차수는 자동 스윕의 이론상 배정. 구동·이론 설정이 다르고 농도가 기록되지 않아, Q 차이를 Triton 농도 효과로 단정할 수 없음.",
    ]
    for y, text in zip((.066, .043, .020), notes):
        fig.text(.045, y, text, fontsize=12.5, color=GRAY)
    path = PDFS / "triton_x100_poster_A2.pdf"
    fig.savefig(path)
    save_figure(fig, "poster_overview_A2")
    plt.close(fig)
    print(f"Created {path.name}", flush=True)


def aligned_phase(z, raw):
    phase = np.rad2deg(np.unwrap(np.angle(z)))
    observed = np.rad2deg(np.unwrap(np.deg2rad(raw["theta"])))
    phase += 360 * round((np.median(observed)-np.median(phase))/360)
    return phase, observed


def make_mode_page(mode):
    fig = plt.figure(figsize=(420/25.4, 297/25.4), facecolor="white")
    fig.text(.06, .955, f"{mode}차 | 공진 응답 비교", fontsize=29, weight="bold")
    fig.text(.06, .916, "DI water + Triton X-100   /   2026.11.06   /   동일 차수에 배정된 두 스윕", fontsize=14, color=GRAY)
    for col, label in enumerate(RUNS):
        run, entry = RUNS[label], RUNS[label]["records"][mode]
        record, color = entry["record"], run["color"]
        left = .075 + col*.49
        fig.text(left, .871, f"{label}   {run['time']}   |   구동 {run['settings']['parameters']['drive_amplitude_fraction']:.1f}",
                 fontsize=19, color=color, weight="bold")
        theory = record["theory_hz"] / 1000
        if accepted(record):
            fig.text(left, .837, q_text(label, mode, uncertainty=True), fontsize=17, color=color, weight="bold")
            fig.text(left, .808, f"f₀ = {record['f0_hz']/1000:.4f} kHz  |  Δf = {record['fit']['linewidth_hz']:.1f} Hz  |  R² = {record['fit_quality']['complex_r_squared']:.4f}", fontsize=12.2)
        else:
            fig.text(left, .837, status_text(label, mode), fontsize=16, color=color, weight="bold")
            fig.text(left, .808, "Q 산출 안 함", fontsize=13, color=GRAY)
        axs = [fig.add_axes([left, .625, .385, .15]),
               fig.add_axes([left, .358, .385, .184]),
               fig.add_axes([left, .128, .385, .15])]
        survey, amplitude, phase = axs
        plot_survey(survey, label, mode, candidates=True)
        survey.set_xlim(*limits(mode))
        survey.set_title(f"전체 탐색  |  이론 {theory:.3f} kHz", loc="left", fontsize=12.5, pad=7)
        survey.set_ylabel("|Z| (10⁶ counts)", fontsize=12)
        survey.set_xlabel("Frequency (kHz)", fontsize=11, labelpad=3)
        for ax in axs:
            clean(ax, 11)
        stages = entry["stages"]
        if not stages:
            for ax in axs:
                ax.text(.5, .5, "미측정\n저장된 스윕 없음", transform=ax.transAxes,
                        ha="center", va="center", fontsize=18, color=color)
                ax.set_xlim(*limits(mode))
                ax.set_yticks([])
            amplitude.set_title("공진 상세 | 데이터 없음", loc="left", fontsize=13)
            phase.set_title("위상 | 데이터 없음", loc="left", fontsize=13)
        else:
            raw = stages.get("fine")
            if raw is None:
                raw = stages["coarse_retry"] if record["status"] == "not_found" else stages["coarse"]
            f = raw["freqs"] / 1000
            amplitude.plot(f, raw["R"]/1e6, color=color, lw=1.2,
                           marker=run["marker"], ms=3, mfc="white", markevery=max(1, len(f)//140))
            observed = np.rad2deg(np.unwrap(np.deg2rad(raw["theta"])))
            phase.plot(f, observed, color=color, lw=1.2,
                       marker=run["marker"], ms=2.6, mfc="white", markevery=max(1, len(f)//140))
            if accepted(record):
                grid, z = entry["fit_grid"], entry["fit_z"]
                fitted_phase, _ = aligned_phase(z, raw)
                amplitude.plot(grid/1000, abs(z)/1e6, color=NAVY, ls="--", lw=2)
                phase.plot(grid/1000, fitted_phase, color=NAVY, ls="--", lw=2)
                for ax in (amplitude, phase):
                    ax.axvline(record["f0_hz"]/1000, color=GRAY, ls=":", lw=1)
                amplitude.set_title("공진 상세 | 정밀 측정 + 복소 피팅", loc="left", fontsize=13, pad=9)
            else:
                amplitude.set_title("공진 상세 | 유효 피팅 없음", loc="left", fontsize=13, pad=9)
                if record["status"] == "ambiguous":
                    for candidate in record.get("candidates", [])[:2]:
                        fc = candidate["frequency_hz"] / 1000
                        amplitude.axvline(fc, color=GRAY, ls="--", lw=1)
                        amplitude.text(fc, .92, f"{fc:.3f}", transform=amplitude.get_xaxis_transform(),
                                       ha="right", va="top", rotation=90, fontsize=11, color=GRAY)
                if record["status"] == "stopped":
                    retry = stages["coarse_retry"]
                    amplitude.plot(retry["freqs"]/1000, retry["R"]/1e6, color=color, ls=":", lw=1.4)
            for ax in (amplitude, phase):
                ax.set_xlim(f.min(), f.max())
                if f.min() <= theory <= f.max():
                    ax.axvline(theory, color=color, ls=(0, (2, 4)), lw=1, alpha=.6)
            phase.set_title("위상 | 연속 위상으로 표시", loc="left", fontsize=13, pad=9)
        amplitude.set_ylabel("|Z| (10⁶ counts)", fontsize=12)
        amplitude.set_xlabel("Frequency (kHz)", fontsize=11, labelpad=3)
        phase.set_ylabel("Phase (deg)", fontsize=12)
        phase.set_xlabel("Frequency (kHz)", fontsize=12)
    fig.legend(handles=[
        Line2D([], [], color=GRAY, lw=1, alpha=.45, label="전체 탐색"),
        Line2D([], [], color=GRAY, marker="o", mfc="white", ms=4, lw=1, label="측정 데이터"),
        Line2D([], [], color=NAVY, ls="--", lw=2, label="복소 피팅"),
        Line2D([], [], color=GRAY, ls=":", lw=1, label="점선: 회색 f₀ / 색상 이론값"),
    ], bbox_to_anchor=(.5, .578), loc="center", ncol=4, fontsize=11.5, columnspacing=2)
    footer = {
        8: "두 스윕의 피팅이 모두 채택됨. 구동 진폭이 달라 원시 진폭의 직접 비교에는 조건 차이가 있음.",
        9: "A: 약 63.483, 66.063 kHz의 유사 후보로 피크 확정 못함. 후보의 Q는 임의로 산출하지 않음.",
        10: "A: 20 Hz 초기 스윕 및 10 Hz 재측정 후 유효 피크 못 찾음. B: Q = 292.23으로 B의 측정 차수 중 최대.",
        11: "† A: 복소 R² = 0.843, NRMSE = 0.396. 저장 피팅은 채택되었으나 형상 불일치로 Q 비교 해석에 주의.",
        12: "A: 전체 초기 스윕에서는 피크 못 찾음. 재측정은 860/1671점에서 중단되어 최종 피크·Q 미확정.",
        13: "A: 미측정.  * B: 진폭 -3 dB 양쪽 교차 미확인. 복소 피팅과 피팅 선폭의 측정 범위 포함 여부로 채택.",
    }[mode]
    fig.text(.06, .058, footer, fontsize=11.3, color=GRAY)
    fig.text(.06, .028, "± 값은 저장된 피팅 내부 표준오차. 반복성·모델 불일치 불포함. 차수는 이론상 배정이며 농도 정보는 원본에 없음.", fontsize=11.3, color=GRAY)
    return fig


def make_details():
    with PdfPages(PDFS / "triton_x100_modes_08_to_13_A3.pdf") as pdf:
        for mode in MODES:
            fig = make_mode_page(mode)
            pdf.savefig(fig)
            save_figure(fig, f"mode_{mode:02d}_comparison")
            plt.close(fig)
            print(f"Created mode {mode}", flush=True)


def make_q_figure():
    fig = plt.figure(figsize=(13.5, 7.2), facecolor="white")
    fig.text(.085, .92, "차수별 Q값 비교", fontsize=25, weight="bold")
    fig.text(.085, .864, "DI water + Triton X-100  |  A 15:16:37 / B 18:08:47", fontsize=13, color=GRAY)
    ax = fig.add_axes([.085, .28, .84, .51])
    q_plot(ax, fontsize=13)
    fig.text(.085, .10, "8차 B/A = 1.281 (+28.1%)   |   11차 B/A = 1.396 (+39.6%)†", fontsize=15, weight="bold")
    fig.text(.085, .055, "† A 11차 형상 불일치 주의. * B 13차 복소 피팅 기반. 오차막대는 피팅 내부 표준오차.", fontsize=11.5, color=GRAY)
    fig.text(.085, .022, "구동·이론 설정이 다르고 농도 정보가 없어, 관측된 Q 차이를 농도 효과로 해석할 수 없음.", fontsize=11.5, color=GRAY)
    save_figure(fig, "q_comparison")
    plt.close(fig)


def write_tables():
    rows = []
    for label, run in RUNS.items():
        for mode in MODES:
            entry = run["records"][mode]
            r = entry["record"]
            good = accepted(r)
            fit, quality = r.get("fit", {}), r.get("fit_quality", {})
            rows.append(dict(run=label, source_folder=run["directory"].name, mode=mode,
                status=r["status"], status_ko=status_text(label, mode), theory_hz=r["theory_hz"],
                peak_hz=r.get("peak_hz", ""), f0_hz=r.get("f0_hz", ""), q=r.get("q", "") if good else "",
                q_fit_std=fit.get("q_std", "") if good else "", f0_fit_std_hz=fit.get("f0_std_hz", ""),
                linewidth_hz=fit.get("linewidth_hz", ""), complex_r_squared=quality.get("complex_r_squared", ""),
                normalized_rmse=quality.get("normalized_rmse", ""), fit_accepted=good,
                drive_fraction=run["settings"]["parameters"]["drive_amplitude_fraction"],
                theory_length_mm=run["settings"]["context"]["beam"]["length_m"]*1000,
                theory_youngs_modulus_gpa=run["settings"]["context"]["beam"]["youngs_modulus_pa"]/1e9,
                warning="피팅 형상 불일치 주의" if (label, mode)==("A",11) else
                        "진폭 -3 dB 양쪽 교차 미확인; 복소 피팅 기반" if (label,mode)==("B",13) else "",
                source_notes="; ".join(r.get("notes", []))))
    write_csv(OUT / "q_results_long.csv", rows)
    pairs = []
    for mode in MODES:
        ra, rb = [RUNS[label]["records"][mode]["record"] for label in RUNS]
        both = accepted(ra) and accepted(rb)
        pairs.append(dict(mode=mode, a_status=status_text("A", mode),
                          a_q=ra.get("q", "") if accepted(ra) else "",
                          b_status=status_text("B", mode), b_q=rb["q"],
                          b_over_a=rb["q"]/ra["q"] if both else "",
                          delta_q_percent=100*(rb["q"]/ra["q"]-1) if both else "",
                          delta_f0_b_minus_a_hz=rb["f0_hz"]-ra["f0_hz"] if both else "",
                          comparison_note="A 피팅 형상 불일치 주의" if mode==11 else
                                          "A 피크/Q 미확정 또는 미측정" if not both else ""))
    write_csv(OUT / "q_comparison.csv", pairs)
    return rows, pairs


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_report(rows, pairs):
    text = """# DI water + Triton X-100: 차수별 공진 및 Q 비교

측정일: 2026-11-06. A와 B는 측정 시작 시각으로 구분했으며, 용액 농도는 제공 데이터에서 확인할 수 없다.

## 산출물

- `output/pdf/triton_x100_20261106/triton_x100_poster_A2.pdf`: A2 가로형 종합 포스터, 1쪽.
- `output/pdf/triton_x100_20261106/triton_x100_modes_08_to_13_A3.pdf`: A3 가로형 차수별 상세 그래프, 8-13차 총 6쪽. 각 쪽에 A/B의 전체 탐색, 공진 상세, 위상 그래프.
- 이 폴더의 `figures/`: 종합 포스터, 차수별 그래프 6개, Q 비교 그래프를 각각 300 dpi PNG 및 SVG로 제공.
- `q_results_long.csv`: 차수별 주파수, Q, 피팅 표준오차, 선폭, 적합도와 상태. UTF-8 BOM 포함.
- `q_comparison.csv`: 같은 차수의 A/B 비교. Q가 없는 경우 빈칸이며 0으로 대체하지 않음.
- `triton_x100_figures_and_results.zip`: PDF, 모든 PNG/SVG, CSV, 분석 설명, 재생성 스크립트, 검증 기록.

## 입력과 조건

| 조건 | A | B |
|---|---:|---:|
| 시작 시각 (KST) | 2026-11-06 15:16:37 | 2026-11-06 18:08:47 |
| 폴더 | auto_sweep_20261106_151637_341384 | auto_sweep_20261106_180847_685493 |
| 구동 진폭 fraction | 0.3 | 0.7 |
| 이론 계산 길이 | 52 mm | 51 mm |
| 이론 계산 Young's modulus | 193 GPa | 197 GPa |
| 이론 유체 밀도 | 998 kg/m³ | 998 kg/m³ |
| 초기 / 정밀 스텝 | 20 / 4 Hz | 20 / 4 Hz |
| 정착 시간 / 점당 표본 | 0.1 s / 512 | 0.1 s / 512 |
| CIC rate / bit shift | 8000 / 21 | 8000 / 21 |
| PLL delay turns | 0.760735 | 0.858201 |

길이와 탄성률은 **이론 계산 입력값**이며 실제 시편 물성이 바뀌었다는 뜻은 아니다. 각 차수는 자동 스윕의 이론상 배정이며 독립적으로 모드 형상을 확인한 결과는 아니다. 주파수 축은 kHz, 진폭은 보정 전 원시 계수(10⁶ counts)이다. 구동 조건이 달라 진폭 크기만으로 시료 차이를 해석하면 안 된다.

## Q 결과

| 차수 | A Q | B Q | B/A | Q 변화 (B/A - 1) |
|---|---:|---:|---:|---:|
"""
    for row in pairs:
        mode = row["mode"]
        av = f"{row['a_q']:.2f}{q_mark('A', mode)}" if row["a_q"] != "" else row["a_status"]
        ratio = f"{row['b_over_a']:.3f}" if row["b_over_a"] != "" else "-"
        delta = f"+{row['delta_q_percent']:.1f}%" if row["delta_q_percent"] != "" else "-"
        text += f"| {mode} | {av} | {row['b_q']:.2f}{q_mark('B', mode)} | {ratio} | {delta} |\n"
    text += """
직접 비교 가능한 차수는 8차와 11차다. B의 Q는 A보다 각각 28.1%, 39.6% 높다. B에서 가장 높은 Q는 10차의 292.23이다. 차수 집합이 달라 전체 평균으로 두 측정을 비교하지 않았다. 반복 측정이 없고 조건도 다르므로 통계적 유의성이나 농도에 따른 변화는 주장하지 않는다.

### 미검출·중단·미측정의 구분

- **A 9차:** 피크 확정 못함. 비슷한 후보가 여러 개여서 자동 배정이 보류됨. 주요 후보는 약 63.483, 66.063 kHz. Q 산출 안 함.
- **A 10차:** 초기 및 재측정 후 유효 피크 못 찾음. Q 산출 안 함.
- **A 12차:** 96.408-113.108 kHz의 전체 초기 스윕에서 기존 검출기로 유효 피크를 못 찾았음. 10 Hz 재측정은 860/1671점, 약 104.998 kHz까지 진행 후 중단됨. 최종 결과는 **측정 중단 / 피크·Q 미확정**. 피크가 물리적으로 존재하지 않는다는 의미는 아님.
- **A 13차:** 저장된 스윕이 없는 미측정 상태. 피크 미검출로 분류하지 않음.

### Q의 출처와 해석

원본 `session.json`의 `fit_accepted = true` 및 `status = complete`에 해당하는 저장 Q만 사용했다. 임의의 재피팅이나 피크 선택은 하지 않았다. 피팅 곡선은 `resonance_fit.py`와 저장된 파라미터로 재구성했고, 저장 `mode_XX_fit.npz`의 진폭·위상 및 `summary.csv`의 Q와 일치함을 확인했다.

복소 모델은 다음과 같다. 여기서 C, b₀, b₁은 복소수이며 f_c는 실제 정밀 스윕 주파수의 평균이다.

`Z(f) = C / [1 - (f/f₀)² + s·i·f/(Qf₀)] + b₀ + b₁(f - f_c)`

이번 채택 결과의 s는 모두 +1이다. 표의 선폭은 모델 파라미터의 관계 `Δf = f₀/Q`로 계산된 값이다. 복소 배경이 있는 전체 진폭에서 단순히 -3 dB 교차점을 읽은 Q와 동일하다고 가정하지 않는다. 그래프는 원시 진폭과 원래 I/Q 좌표를 유지했고, 위상은 시각화를 위해 unwrap했다. 데이터 스무딩은 그림에 적용하지 않았다.

- **† A 11차:** 저장 기준에서는 채택되었지만 복소 R² = 0.8428, NRMSE = 0.3965로 다른 채택 결과보다 형상 일치가 낮다. Q = 29.78은 모델 의존성을 고려한 참고값으로 읽어야 한다. 그에 따른 B/A 비율도 주의해서 해석해야 한다.
- **\* B 13차:** 진폭의 -3 dB 양쪽 교차가 검출되지 않았음. 복소 적합도 R² = 0.9955 및 피팅 선폭 범위가 실제 스윕에 포함되는지에 근거해 저장 프로그램이 채택한 Q = 26.29다. 직접 -3 dB 측정 Q가 아니다.
- 그래프의 ±와 오차막대는 저장된 피팅 내부 표준오차 `q_std`이다. 반복 측정 표준편차나 전체 측정 불확도가 아니다. 큰 reduced chi-square와 모델 불일치가 있어 이 표준오차를 전체 정확도로 해석하면 안 된다. 특히 A 11차의 형상 불일치와 B 13차의 모델 의존성은 작은 표준오차로 해소되지 않는다.

구동 fraction 및 이론 계산 조건이 다르고 Triton X-100 농도 정보가 없으므로, 관측된 Q 차이를 Triton 농도·점성 변화에 의한 효과로 단정할 수 없다.

## 재생성 및 검증

프로젝트의 Python 환경에서 `python analysis_outputs/triton_x100_20261106/make_posters.py`를 실행한다. NumPy, SciPy, Matplotlib와 프로젝트 `resonance_fit.py`가 필요하다. 한글 폰트는 Windows 맑은 고딕을 사용한다.

검증: 원시 진폭과 hypot(I,Q)의 일치, 주파수 단조성·유한성, 저장 피팅의 주파수/진폭/위상 일치, summary Q의 일치, exp(logQ) 및 f₀/Q의 일치, 복소 R² 재계산을 검사한다. `verification.json`에 수치 검증 결과와 입력 파일 SHA-256을 기록한다. PDF는 생성 후 Poppler로 렌더링해 시각 확인한다.
"""
    (OUT / "README_분석결과.md").write_text(text, encoding="utf-8")


def write_manifest():
    sources = []
    for label, run in RUNS.items():
        paths = [run["directory"] / name for name in ("session.json", "settings.json", "summary.csv")]
        paths.extend(run["directory"].glob("mode_*_coarse.npz"))
        paths.extend(run["directory"].glob("mode_*_coarse_retry.npz"))
        paths.extend(run["directory"].glob("mode_*_fine.npz"))
        paths.extend(run["directory"].glob("mode_*_fit.npz"))
        for path in sorted(paths):
            sources.append(dict(run=label, path=str(path.relative_to(ROOT)),
                                sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    result = dict(accepted_fits_checked=len(VERIFICATION), fits=VERIFICATION,
                  a12_initial_peak_count=0, a12_retry_points=860, a12_retry_planned_points=1671,
                  input_files=sources,
                  model_code_sha256=hashlib.sha256((ROOT / "resonance_fit.py").read_bytes()).hexdigest(),
                  python_version=sys.version, numpy_version=np.__version__, matplotlib_version=matplotlib.__version__)
    (OUT / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


def package():
    path = OUT / "triton_x100_figures_and_results.zip"
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for file in sorted(FIGS.iterdir()):
            archive.write(file, "figures/" + file.name)
        for file in sorted(PDFS.glob("*.pdf")):
            archive.write(file, "pdf/" + file.name)
        for name in ("q_results_long.csv", "q_comparison.csv", "README_분석결과.md", "verification.json", "make_posters.py"):
            archive.write(OUT / name, name)
    print(f"Packaged {path.name}", flush=True)


def main():
    for path in (OUT, FIGS, PREVIEWS, PDFS):
        path.mkdir(parents=True, exist_ok=True)
    load_data()
    setup_style()
    rows, pairs = write_tables()
    write_report(rows, pairs)
    write_manifest()
    make_overview()
    make_details()
    make_q_figure()
    package()
    print(f"Verified {len(VERIFICATION)} saved fits. All exports complete.", flush=True)


if __name__ == "__main__":
    main()
