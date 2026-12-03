"""Show saved broad scans, old picks, and revised peak proposals."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(directory, modes=(4, 8)):
    directory = Path(directory)
    saved = json.loads((directory/"selection_replay.json").read_text(encoding="utf-8"))
    records = json.loads((directory/"session.json").read_text(encoding="utf-8"))["records"]
    fig, axes = plt.subplots(len(modes), 1, figsize=(12, 4*len(modes)), squeeze=False)
    for axis, mode in zip(axes[:, 0], modes):
        proposal = next(row for row in saved if row["mode"] == mode)
        record = next(row for row in records if row["mode"] == mode)
        with np.load(directory/f"mode_{mode:02d}_coarse.npz", allow_pickle=False) as data:
            axis.plot(data["freqs"], data["R"]/1e6, color="#225ea8", lw=1.7,
                      label="measured coarse amplitude")
        old = proposal["previous_peak_hz"]
        new = proposal["revised_coarse_peak_hz"]
        low, high = proposal["proposed_fine_range_hz"]
        axis.axvspan(low, high, color="#41ab5d", alpha=.15, label="revised fine range")
        axis.axvline(record["theory_hz"], color="#777777", ls=":", label="theory")
        axis.axvline(old, color="#d7301f", ls="--", lw=1.6, label=f"old pick {old:,.0f} Hz")
        axis.axvline(new, color="#238b45", ls="-", lw=1.6, label=f"revised pick {new:,.0f} Hz")
        axis.set(title=f"Mode {mode}: peak selection from the saved coarse scan",
                 xlabel="Frequency (Hz)", ylabel="Amplitude (million FPGA counts)")
        axis.grid(alpha=.2)
        axis.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    path = directory/"peak_selection_review.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory")
    print(plot(parser.parse_args().directory))
