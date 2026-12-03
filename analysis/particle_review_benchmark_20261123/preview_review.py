import os
os.environ['QT_QPA_PLATFORM']='offscreen'
import json
import sys
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from PyQt5 import QtWidgets
from particle_review_gui import ReviewWindow,configure_application,Worker
from benchmark_particle_review import process_peak_memory_bytes

app=QtWidgets.QApplication([]);configure_application(app)
window=ReviewWindow();errors=[];window.error=errors.append
started=time.perf_counter()
window.load_file(ROOT/'PS400um_pingpong/raw_20261119_135632_PS400um_autopingpong3.csv')
load_gui_s=time.perf_counter()-started
window.end.setValue(120);window.pending_settings=window.get_settings()
window.pending_detection_options=window.get_detection_options()
worker=Worker(window.data,window.pending_settings,window.pending_detection_options)
worker.report_ready.connect(window.set_detection_report);worker.done.connect(window.analysis_done)
worker.failed.connect(errors.append);worker.run()
window.show();app.processEvents()
window.grab().save(str(Path(__file__).with_name('offline_review_preview.png')))
Path(__file__).with_name('gui_validation.json').write_text(json.dumps(dict(
    cached_load_and_gui_s=load_gui_s,rows=len(window.data),events=len(window.events),errors=errors,
    process_peak_working_set_bytes=process_peak_memory_bytes()),indent=2),encoding='utf-8')
window.close();app.processEvents()
if errors:raise SystemExit(str(errors))
