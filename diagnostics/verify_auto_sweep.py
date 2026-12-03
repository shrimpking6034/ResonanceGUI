"""Validate and plot a saved automatic sweep without touching hardware."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fpga_auto_sweep import load_auto_session, write_json


def verify(directory):
    directory = Path(directory)
    session, stages = load_auto_session(directory)
    settings = json.loads((directory/"settings.json").read_text(encoding="utf-8"))
    expected_modes = list(range(settings["settings"]["first_mode"], settings["settings"]["last_mode"]+1))
    errors = []
    if session["status"] != "complete":
        errors.append("Session did not complete")
    if [r["mode"] for r in session["records"]] != expected_modes:
        errors.append("Mode range mismatch")
    for stage in stages:
        d = stage["data"]
        if len(d["freqs"]) != stage["total"] and stage["status"] == "complete":
            errors.append(stage["file"]+": point count mismatch")
        if any(not np.all(np.isfinite(d[key])) for key in ("freqs", "R", "theta", "X", "Y")):
            errors.append(stage["file"]+": nonfinite measurement")
        if len(d["freqs"]) > 1:
            if not np.allclose(np.diff(d["requested_freqs"]), stage["step_hz"], rtol=0, atol=1e-8):
                errors.append(stage["file"]+": requested step mismatch")
            if not np.allclose(np.diff(d["freqs"]), stage["step_hz"], rtol=0, atol=.003):
                errors.append(stage["file"]+": NCO step mismatch")
        if not np.all(d["n_samples"] == stage["samples"]):
            errors.append(stage["file"]+": sample count mismatch")
        if not (directory/(stage["file"]+".csv")).exists():
            errors.append(stage["file"]+": CSV missing")
    modes_with_fine = sorted(set(s["mode"] for s in stages if s["stage"].startswith("fine")))
    result = dict(session_status=session["status"], expected_modes=expected_modes,
                  modes_with_fine=modes_with_fine, stage_count=len(stages),
                  total_points=sum(len(s["data"]["freqs"]) for s in stages),
                  accepted_fit_modes=[r["mode"] for r in session["records"] if r.get("fit_accepted")],
                  validation_errors=errors)
    write_json(directory/"validation.json", result)
    fig, axes = plt.subplots(len(expected_modes), 1, figsize=(12, 2.7*len(expected_modes)), squeeze=False)
    for axis, record in zip(axes[:, 0], session["records"]):
        selected = [s for s in stages if s["mode"] == record["mode"]]
        for stage in selected:
            data = stage["data"]
            axis.plot(data["freqs"], data["R"], label=stage["stage"], lw=1.2)
        fit_path = directory/f"mode_{record['mode']:02d}_fit.npz"
        if fit_path.exists():
            with np.load(fit_path) as fit:
                axis.plot(fit["freqs"], fit["R"], "k--", lw=1.2, label="complex fit")
        axis.axvline(record["theory_hz"], color="gray", ls=":", label="theory")
        f0 = record.get("f0_hz")
        suffix = f" | f0={f0:.3f} Hz | Q={record['q']:.1f}" if f0 else ""
        axis.set_title(f"Mode {record['mode']} | {record['status']}"+suffix)
        axis.set_ylabel("Amplitude (counts)")
        axis.set_xlabel("Frequency (Hz)")
        axis.grid(alpha=.2)
        axis.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(directory/"all_modes.png", dpi=140)
    plt.close(fig)
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory")
    verify(parser.parse_args().directory)
