"""Re-evaluate saved coarse scans without acquiring new FPGA measurements."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fpga_auto_sweep import (AutoSweepSettings, fine_window, peak_candidates,
                             reconcile_coarse_candidates, write_json)


def replay(directory):
    directory = Path(directory)
    settings = json.loads((directory/"settings.json").read_text(encoding="utf-8"))
    session = json.loads((directory/"session.json").read_text(encoding="utf-8"))
    config = AutoSweepSettings(**settings["settings"])
    output = []
    for record, plan in zip(session["records"], settings["plans"]):
        original_path = directory/f"mode_{record['mode']:02d}_coarse.npz"
        if not original_path.exists():
            continue
        with np.load(original_path, allow_pickle=False) as raw:
            candidates, _ = peak_candidates(raw, plan["theory_hz"], plan["allowed_low"], plan["allowed_high"])
        retry = next((stage for stage in record["stages"] if stage["stage"] == "coarse_retry"), None)
        step = config.coarse_step_hz
        if retry:
            with np.load(directory/(retry["file"]+".npz"), allow_pickle=False) as raw:
                retry_candidates, _ = peak_candidates(raw, plan["theory_hz"], retry["low_hz"], retry["high_hz"])
            first = candidates[0] if candidates else None
            candidates = reconcile_coarse_candidates(
                candidates, retry_candidates, plan["theory_hz"], plan["low"], plan["high"],
                retry["low_hz"], retry["high_hz"], config.coarse_step_hz,
                first is None or first["edge"])
            step = retry["step_hz"]
        selected = candidates[0] if candidates else None
        fine_range = (fine_window(selected, candidates, plan, config, step)[:2]
                      if selected else None)
        output.append(dict(mode=record["mode"], previous_peak_hz=record.get("peak_hz"),
                           revised_coarse_peak_hz=selected["frequency_hz"] if selected else None,
                           revised_coarse_width_hz=selected["linewidth_hz"] if selected else None,
                           proposed_fine_range_hz=fine_range,
                           candidates=[dict(frequency_hz=c["frequency_hz"],
                                            peak_height=c["peak_height"],
                                            prominence=c["prominence"], score=c["score"])
                                       for c in candidates]))
    path = directory/"selection_replay.json"
    write_json(path, output)
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory")
    replay(parser.parse_args().directory)
