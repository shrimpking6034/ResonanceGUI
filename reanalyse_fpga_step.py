"""Offline review of saved FPGA delay steps; never connects to hardware."""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path

import numpy as np

from fpga_pll_response import analyze_fpga_step_response, step_response_assessment, save_step_response


def review(source, destination):
    source = Path(source)
    metadata = json.loads(source.read_text(encoding='utf-8-sig'))
    raw = source.with_suffix('.csv')
    with raw.open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(line for line in handle if not line.startswith('#')))
    t = np.array([float(row['Time_s']) for row in rows])
    y = np.array([float(row['Frequency_Hz']) for row in rows])
    args = dict(step_time_s=metadata['step_time_s'], restore_time_s=metadata['restore_time_s'],
                delay_step_turns=metadata['delay_step_turns'])
    response = analyze_fpga_step_response(t, y, **args)
    recovery = analyze_fpga_step_response(t, y, step_time_s=metadata['restore_time_s'],
                restore_time_s=float(t[-2]), delay_step_turns=-metadata['delay_step_turns'])
    assessment = step_response_assessment(response, recovery, metadata['target_bandwidth_hz'])
    destination = Path(destination) / source.stem
    destination.mkdir(parents=True, exist_ok=False)
    report = dict(source_json=str(source.resolve()), source_csv=str(raw.resolve()),
        original_response=metadata, revised_response=asdict(response),
        revised_recovery=asdict(recovery), assessment=assessment)
    (destination/'review.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    save_step_response(destination, t, y, [row['Segment'] for row in rows], response,
                       dict(step_time_s=args['step_time_s'], restore_time_s=args['restore_time_s'],
                            source_json=str(source.resolve()), bandwidth_assessment=assessment))
    return dict(source=source.name, bandwidth_hz=response.bandwidth_hz,
                recovery_bandwidth_hz=recovery.bandwidth_hz,
                overshoot_percent=response.overshoot_percent,
                model_accepted=assessment['model_accepted'],
                target_bandwidth_met=assessment['target_bandwidth_met'],
                review=str((destination/'review.json').resolve()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', nargs='+', type=Path, help='Saved step-response JSON files')
    parser.add_argument('--output', type=Path,
        default=Path('diagnostics')/('step_review_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')))
    options = parser.parse_args()
    for source in options.source:
        print(json.dumps(review(source, options.output), ensure_ascii=False))
