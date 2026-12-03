"""Offline GUI for ping-pong particle analysis and publication figure export."""

from pathlib import Path
from functools import partial
import sys

from PyQt5 import QtCore, QtWidgets
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
import pandas as pd

from particle_detection import AnalysisCancelled
from pingpong_review import END_METRICS, METRICS, analyze_recordings, draw_figure, export_review


class ReviewWorker(QtCore.QThread):
    completed = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)
    progress = QtCore.pyqtSignal(int, int, str)

    def __init__(self, operation, *args):
        super().__init__()
        self.operation, self.args = operation, args

    def run(self):
        try:
            result = self.operation(*self.args, progress=self.progress.emit,
                                    cancelled=self.isInterruptionRequested)
        except AnalysisCancelled:
            self.completed.emit(None)
        except Exception as exc:
            self.failed.emit(str(exc))
        else:
            self.completed.emit(result)


class PingPongReviewWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.paths = ()
        self.result = self.worker = None
        self.closing = False
        folder = Path(__file__).resolve().parent / "PS400um_pingpong"
        self.input_dir = folder if folder.is_dir() else Path.cwd()
        self.setWindowTitle("Ping-Pong Review")
        self.resize(1210, 830)

        page = QtWidgets.QWidget()
        self.setCentralWidget(page)
        layout = QtWidgets.QVBoxLayout(page)
        actions = QtWidgets.QHBoxLayout()
        layout.addLayout(actions)
        self.open_button = QtWidgets.QPushButton("원본 CSV 추가…")
        self.remove_button = QtWidgets.QPushButton("선택 파일 제거")
        self.analyze_button = QtWidgets.QPushButton("분석 시작")
        self.cancel_button = QtWidgets.QPushButton("취소")
        self.export_button = QtWidgets.QPushButton("그림 및 통계 저장…")
        self.svg_check = QtWidgets.QCheckBox("SVG")
        self.png_check = QtWidgets.QCheckBox("PNG (450 dpi)")
        self.export_scope = QtWidgets.QComboBox()
        for text, key in (("개별 + 통합", "all"), ("개별 Run만", "runs"),
                          ("전체 통합만", "pooled"), ("화면의 기록만", "current")):
            self.export_scope.addItem(text, key)
        for widget in (self.svg_check, self.png_check):
            widget.setChecked(True)
            widget.toggled.connect(self._update_controls)
        for widget in (self.open_button, self.remove_button, self.analyze_button, self.cancel_button):
            actions.addWidget(widget)
        actions.addStretch()
        actions.addWidget(QtWidgets.QLabel("저장 범위"))
        for widget in (self.export_scope, self.svg_check, self.png_check, self.export_button):
            actions.addWidget(widget)

        self.file_list = QtWidgets.QListWidget()
        self.file_list.setMaximumHeight(94)
        self.file_list.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.file_list.itemSelectionChanged.connect(self._update_controls)
        layout.addWidget(self.file_list)
        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(6)
        layout.addWidget(self.progress_bar)

        filters = QtWidgets.QHBoxLayout()
        self.scope = QtWidgets.QComboBox()
        self.scope.setMinimumContentsLength(19)
        self.scope.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.kind = QtWidgets.QComboBox()
        self.kind.addItem("상자수염 그림", "boxplot")
        self.kind.addItem("히스토그램 · 0.01 Hz", "histogram")
        self.metric_set = QtWidgets.QComboBox()
        self.metric_set.addItem("양끝 안티노드", "ends")
        self.metric_set.addItem("통과 전체 딥 깊이", "whole")
        for text, selector in (("기록", self.scope), ("그림", self.kind), ("측정 기준", self.metric_set)):
            filters.addWidget(QtWidgets.QLabel(text))
            filters.addWidget(selector)
            selector.currentIndexChanged.connect(self._refresh_preview)
        filters.addStretch()
        layout.addLayout(filters)

        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        layout.addWidget(split, 1)
        self.figure = Figure(facecolor="white")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setMinimumHeight(310)
        split.addWidget(self.canvas)
        self.table = QtWidgets.QTableWidget()
        self.table.setColumnCount(7)
        self.table.setHorizontalHeaderLabels(["측정 기준", "방향", "n", "중앙값 (Hz)", "평균 (Hz)",
                                              "SD (Hz)", "Q1–Q3 (Hz)"])
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        split.addWidget(self.table)
        split.setSizes([510, 180])

        self.open_button.clicked.connect(self.choose_files)
        self.remove_button.clicked.connect(self.remove_files)
        self.analyze_button.clicked.connect(self.start_analysis)
        self.cancel_button.clicked.connect(self.cancel_worker)
        self.export_button.clicked.connect(self.save_results)
        self.statusBar().showMessage("Run 1–6 기준 · 7피크 · 초기 blank 8초 · SG 10 ms")
        self._update_controls()

    def choose_files(self):
        names, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self, "핑퐁 원본 CSV 추가", str(self.input_dir), "CSV (*.csv)")
        if names:
            self.input_dir = Path(names[0]).parent
            self.set_files([*self.paths, *names])

    def set_files(self, names):
        paths = tuple(dict.fromkeys(Path(name).resolve() for name in names))
        if paths == self.paths:
            return
        self.paths = paths
        self.result = None
        self.scope.clear()
        self.figure.clear()
        self.canvas.draw_idle()
        self.table.setRowCount(0)
        self.file_list.clear()
        for path in self.paths:
            item = QtWidgets.QListWidgetItem(path.name)
            item.setToolTip(str(path))
            self.file_list.addItem(item)
        self.statusBar().showMessage(f"원본 {len(self.paths)}개 · 개별 Run과 전체 통합을 함께 분석합니다.")
        self._update_controls()

    def remove_files(self):
        removed = {self.file_list.row(item) for item in self.file_list.selectedItems()}
        self.set_files([path for i, path in enumerate(self.paths) if i not in removed])

    def _update_controls(self):
        idle = self.worker is None
        ready = idle and self.result is not None
        self.open_button.setEnabled(idle)
        self.remove_button.setEnabled(idle and bool(self.file_list.selectedItems()))
        self.analyze_button.setEnabled(idle and bool(self.paths))
        self.cancel_button.setEnabled(not idle)
        for widget in (self.scope, self.kind, self.metric_set):
            widget.setEnabled(ready)
        self.export_scope.setEnabled(ready)
        for widget in (self.svg_check, self.png_check):
            widget.setEnabled(idle)
        self.export_button.setEnabled(ready and (self.svg_check.isChecked() or self.png_check.isChecked()))

    def _start_worker(self, operation, *args):
        self.worker = ReviewWorker(operation, *args)
        self.worker.progress.connect(self._progress)
        self.worker.failed.connect(self._show_error)
        self.worker.completed.connect(self._show_result)
        self.worker.finished.connect(self._worker_finished)
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(0)
        self._update_controls()
        self.worker.start()

    def start_analysis(self):
        self.statusBar().showMessage("원본 분석 중…")
        self._start_worker(analyze_recordings, self.paths)

    def save_results(self):
        directory = QtWidgets.QFileDialog.getExistingDirectory(self, "결과를 저장할 폴더", str(self.input_dir))
        if directory:
            formats = tuple(name for name, check in (("svg", self.svg_check), ("png", self.png_check))
                            if check.isChecked())
            scope = self.export_scope.currentData()
            scopes = {"all": self.result.scopes, "runs": self.result.scopes[:-1],
                      "pooled": ["Pooled"], "current": [self.scope.currentData()]}[scope]
            self.statusBar().showMessage("그림 및 통계 저장 중…")
            self._start_worker(partial(export_review, scopes=scopes), self.result,
                               directory, self.metric_set.currentData(), formats)

    def cancel_worker(self):
        self.worker.requestInterruption()
        self.cancel_button.setEnabled(False)
        self.statusBar().showMessage("현재 처리 구간이 끝나면 취소합니다.")

    def _progress(self, done, total, current):
        if self.worker is None or self.worker.isInterruptionRequested():
            return
        self.progress_bar.setRange(0, total)
        self.progress_bar.setValue(done)
        self.statusBar().showMessage(current)

    def _show_error(self, message):
        if not self.closing:
            self.statusBar().showMessage("작업 실패")
            QtWidgets.QMessageBox.warning(self, "핑퐁 분석", message)

    def _show_result(self, result):
        if self.closing:
            return
        if result is None:
            self.statusBar().showMessage("작업 취소")
            return
        self.progress_bar.setValue(self.progress_bar.maximum())
        if isinstance(result, Path):
            self.statusBar().showMessage(f"저장 완료 · {result}")
            return
        self.result = result
        with QtCore.QSignalBlocker(self.scope):
            self.scope.clear()
            for row in result.runs.itertuples(index=False):
                self.scope.addItem(f"{row.run} · {row.file}", row.run)
                self.scope.setItemData(self.scope.count() - 1, row.source_path, QtCore.Qt.ToolTipRole)
            self.scope.addItem("전체 통합", "Pooled")
            self.scope.setCurrentIndex(self.scope.count() - 1)
        self._refresh_preview()
        count = result.transits.status.eq("included").sum()
        excluded = len(result.transits) - count
        self.statusBar().showMessage(
            f"분석 완료 · 유효 통과 {count:,}회 · 왕복 {len(result.pairs):,}쌍 · 제외 {excluded:,}회")

    def _worker_finished(self):
        self.worker.deleteLater()
        self.worker = None
        if self.closing:
            self.close()
        else:
            self._update_controls()

    def _refresh_preview(self):
        scope = self.scope.currentData()
        if self.result is None or scope is None:
            return
        self.scope.setToolTip(self.scope.itemData(self.scope.currentIndex(), QtCore.Qt.ToolTipRole) or "")
        mode = self.metric_set.currentData()
        draw_figure(self.figure, self.result, scope, self.kind.currentData(), mode)
        self.canvas.draw_idle()
        stats = self.result.statistics
        selected = stats[(stats.run == scope) & (
            stats.metric.isin(END_METRICS) if mode == "ends" else stats.metric.eq("dip_depth_hz"))]
        self.table.setRowCount(len(selected))

        def number(value):
            return f"{value:.4f}" if pd.notna(value) else "—"

        for i, row in enumerate(selected.itertuples(index=False)):
            cells = [METRICS[row.metric], row.group, f"{row.n:,}", number(row.median_hz),
                     number(row.mean_hz), number(row.sd_hz),
                     f"{number(row.q1_hz)}–{number(row.q3_hz)}" if row.n else "—"]
            for j, value in enumerate(cells):
                self.table.setItem(i, j, QtWidgets.QTableWidgetItem(value))

    def closeEvent(self, event):
        if self.worker is None:
            event.accept()
        else:
            self.closing = True
            self.cancel_worker()
            event.ignore()


def main():
    app = QtWidgets.QApplication(sys.argv[:1])
    window = PingPongReviewWindow()
    if len(sys.argv) > 1:
        window.set_files(sys.argv[1:])
    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
