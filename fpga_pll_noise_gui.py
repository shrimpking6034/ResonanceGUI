"""Drive/PLL noise experiment controls and offline comparisons."""
from datetime import datetime
from pathlib import Path
import re

import numpy as np
import pyqtgraph as pg
from PyQt5.QtWidgets import (QWidget,QVBoxLayout,QGridLayout,QHBoxLayout,QLabel,QLineEdit,
    QSpinBox,QCheckBox,QPushButton,QMessageBox,QTabWidget,QComboBox)
from fpga_i18n import FileDialog as QFileDialog
from fpga_parameter_sweep_gui import table,fill_table,spin
from fpga_initial_resonance import verification_bounds
from fpga_pll_noise_sweep import PLLNoiseSettings,PLLNoiseSweepWorker,load_noise_experiment,group_noise_runs


class PLLNoiseSweepMixin:
    def _noise_busy(self):
        worker=getattr(self,'noise_worker',None)
        return bool(worker and worker.isRunning())

    def _auto_busy(self):
        return self._noise_busy() or super()._auto_busy()

    def _build_pll_noise_sweep(self):
        self.noise_worker=None;self.noise_directory=None
        panel=QWidget();layout=QVBoxLayout(panel);grid=QGridLayout()
        self.noise_drives=QLineEdit('0.05, 0.1, 0.2, 0.3, 0.5')
        self.noise_warmup=spin(0,600,10,1);self.noise_duration=spin(1,600,60,1)
        self.noise_repeats=QSpinBox();self.noise_repeats.setRange(1,20);self.noise_repeats.setValue(3)
        self.noise_seed=QSpinBox();self.noise_seed.setRange(0,2147483647)
        for i,(label,field) in enumerate([('Drive 목록 (FS)',self.noise_drives),
                ('PLL 검증 후 대기 (s)',self.noise_warmup),('조건별 기록 (s)',self.noise_duration),
                ('조건별 반복',self.noise_repeats),('무작위 seed',self.noise_seed)]):
            title=QLabel(label);title.setWordWrap(True)
            grid.addWidget(title,0,i);grid.addWidget(field,1,i)
            grid.setColumnStretch(i,2 if i==0 else 1)
        layout.addLayout(grid)
        options=QHBoxLayout()
        self.noise_random=QCheckBox('반복 묶음 내 무작위 순서');self.noise_random.setChecked(True)
        self.noise_agc=QCheckBox('이 실험에서 AGC 사용')
        self.noise_blank=QCheckBox('Blank · 입자 없는 유동 조건')
        for control in (self.noise_random,self.noise_agc,self.noise_blank): options.addWidget(control)
        layout.addLayout(options)
        strategy=QHBoxLayout();strategy.addWidget(QLabel('Delay 비교 기준'))
        self.noise_strategy=QComboBox()
        self.noise_strategy.addItem('검증된 영점 delay 기준 비교 (권장)','error_zero')
        self.noise_strategy.addItem('진폭 최대점 최적화 필수 (기존 방식)','optimized_peak')
        strategy.addWidget(self.noise_strategy);layout.addLayout(strategy)
        self.noise_notes=QLineEdit();self.noise_notes.setPlaceholderText('피에조·장착·유동 조건 메모')
        layout.addWidget(self.noise_notes)
        info=QLabel('현재 선택 모드·Sweeper 범위·BW·CIC를 사용합니다. Drive마다 공진·영점·안정 추적을 검증합니다. 진폭 최대점 최적화는 비교 기준에서 선택합니다. '
            '압력 설정은 실험 중 고정되며, 입자가 있으면 노이즈 통계에 포함됩니다. AGC 켬/끔은 별도 실험으로 비교하세요.')
        info.setWordWrap(True);layout.addWidget(info)
        self.noise_plan=QLabel();layout.addWidget(self.noise_plan)
        self.noise_drives.textChanged.connect(self._update_noise_plan)
        for control in (self.noise_warmup,self.noise_duration,self.noise_repeats):
            control.valueChanged.connect(self._update_noise_plan)
        self._update_noise_plan()
        buttons=QHBoxLayout()
        self.noise_start=QPushButton('PLL Drive Noise 실험 시작')
        self.noise_stop=QPushButton('실험 중지');self.noise_stop.setEnabled(False)
        self.noise_open=QPushButton('저장된 PLL Noise 실험 열기')
        self.noise_start.clicked.connect(self.start_pll_noise_sweep)
        self.noise_stop.clicked.connect(self.stop_pll_noise_sweep)
        self.noise_open.clicked.connect(self.open_pll_noise_sweep)
        for button in (self.noise_start,self.noise_stop,self.noise_open): buttons.addWidget(button)
        layout.addLayout(buttons)
        self.noise_status=QLabel('PLL Noise: 준비');self.noise_status.setWordWrap(True);layout.addWidget(self.noise_status)
        self.noise_path=QLabel('');self.noise_path.setWordWrap(True);layout.addWidget(self.noise_path)
        self.noise_table=table(['Run','Drive FS','Repeat','Status','Stage','Delay strategy','Peak confirmed','f0 Hz','Q',
            'Detrended σ Hz','Drift Hz/s','Allan Hz (~0.1 s)','Samples','Error'])
        self.noise_table.setMaximumHeight(220);layout.addWidget(self.noise_table)
        plots=QTabWidget();self.noise_std_plot=pg.PlotWidget();self.noise_psd_plot=pg.PlotWidget();self.noise_allan_plot=pg.PlotWidget()
        for plot,label in [(self.noise_std_plot,'σ vs Drive'),(self.noise_psd_plot,'PSD'),(self.noise_allan_plot,'Allan deviation')]:
            plot.showGrid(x=True,y=True,alpha=.2);plots.addTab(plot,label)
        self.noise_std_plot.setLabel('bottom','Drive (FS)');self.noise_std_plot.setLabel('left','Detrended std (Hz)')
        self.noise_psd_plot.setLabel('bottom','Fourier frequency (Hz)');self.noise_psd_plot.setLabel('left','PSD (Hz²/Hz)')
        self.noise_allan_plot.setLabel('bottom','Tau (s)');self.noise_allan_plot.setLabel('left','Raw Allan deviation (Hz)')
        for plot in (self.noise_std_plot,self.noise_psd_plot,self.noise_allan_plot):
            for side in ('left','bottom'): plot.getAxis(side).enableAutoSIPrefix(False)
        self.noise_psd_plot.setLogMode(x=True,y=True);self.noise_allan_plot.setLogMode(x=True,y=True)
        self.noise_psd_plot.addLegend(colCount=2);self.noise_allan_plot.addLegend(colCount=2)
        layout.addWidget(plots)
        self.noise_tab_index=self.tabs.addTab(panel,'⑧ PLL Drive Noise')

    def _update_noise_plan(self,*args):
        count=len([v for v in re.split(r'[,;\s]+',self.noise_drives.text().strip()) if v])*self.noise_repeats.value()
        minimum=count*(self.noise_warmup.value()+self.noise_duration.value())
        self.noise_plan.setText(f'예정 {count}회 · 대기+기록 최소 {minimum/60:.1f}분 + 공진·PLL 검증 시간')

    def start_pll_noise_sweep(self,checked=False,*,directory=None):
        if self._pressure_feedback_busy():
            QMessageBox.warning(self, "차압 자동 유지", "차압 자동 유지를 해제한 뒤 PLL Noise 실험을 시작하세요.")
            return
        try:
            if self.fpga is None: raise ValueError('FPGA 연결이 필요합니다.')
            if self._auto_busy() or self.pingpong_active or self.baseline_active:
                raise ValueError('진행 중인 측정이 끝난 뒤 PLL Noise 실험을 시작하세요.')
            for name in ('sweep_worker','fpga_error_worker','fpga_delay_worker','fpga_response_worker'):
                worker=getattr(self,name,None)
                if worker is not None and worker.isRunning():
                    raise ValueError('진행 중인 FPGA 측정이 끝난 뒤 실행하세요.')
            parameters=self._fpga_parameters()
            low,high=verification_bounds(parameters.frequency_hz,self.f_start_spin.value(),self.f_stop_spin.value(),
                                        [p[0] for p in self._peak_candidates])
            settings=PLLNoiseSettings(drives=tuple(float(v) for v in re.split(r'[,;\s]+',self.noise_drives.text().strip()) if v),
                warmup_s=self.noise_warmup.value(),record_s=self.noise_duration.value(),repeats=self.noise_repeats.value(),
                randomize=self.noise_random.isChecked(),seed=self.noise_seed.value(),agc=self.noise_agc.isChecked(),
                blank=self.noise_blank.isChecked(),low_hz=low,high_hz=high,peak_half_width=self.fpga_peak_width_spin.value(),
                delay_strategy=self.noise_strategy.currentData(),
                validation_settings=self._validation_settings().to_dict())
            settings.validate(parameters)
            if directory is None:
                parent=QFileDialog.getExistingDirectory(self,'PLL Noise 저장 위치',str(Path.cwd()))
                if not parent: return
                directory=Path(parent)/datetime.now().strftime('pll_noise_%Y%m%d_%H%M%S_%f')
            if Path(directory).exists(): raise ValueError('새 실험 폴더가 필요합니다.')
            if self.plotter_worker and self.plotter_worker.isRunning():
                self.stop_plotter()
                if self.plotter_worker and self.plotter_worker.isRunning(): raise ValueError('Plotter 종료 후 다시 실행하세요.')
            if self.pll_enable_btn.isChecked(): self.pll_enable_btn.setChecked(False)
            self._reset_pll_verification_display()
            context=dict(notes=self.noise_notes.text(),pressure_commands=dict(self.pressure_commands),
                         metadata=self._capture_measurement_metadata(False))
            worker=PLLNoiseSweepWorker(self.fpga,parameters,settings,directory,context=context)
            self.noise_worker=self.sweep_worker=worker;self.noise_directory=Path(directory)
            self.noise_path.setText(str(directory));self._fill_noise_table(worker.runs)
            for plot in (self.noise_std_plot,self.noise_psd_plot,self.noise_allan_plot): plot.clear()
            worker.progress.connect(self.noise_status.setText)
            worker.diagnostic.connect(self._show_validation_diagnostic)
            worker.run_done.connect(self._noise_run_done)
            worker.finished.connect(self._noise_finished)
            self._lock_auto_controls(True);self.auto_stop_btn.setEnabled(False);self.noise_stop.setEnabled(True)
            self._set_auto_drive_indicator(True);self.tabs.setCurrentIndex(self.noise_tab_index)
            worker.start()
        except Exception as exc: QMessageBox.warning(self,'PLL Noise 시작 실패',str(exc))

    def stop_pll_noise_sweep(self):
        if self.noise_worker:
            self.noise_worker.stop();self.noise_status.setText('중지 요청 · 부분 데이터 저장 및 출력 정지 중')

    def _fill_noise_table(self,runs):
        keys=('id','drive','repeat','status','stage','delay_strategy','amplitude_peak_confirmed','f0_hz','q','detrended_std_hz',
              'drift_hz_per_s','allan_hz','samples','error')
        fill_table(self.noise_table,[[r.get(k) if k!='error' else r.get('error') or r.get('quality_note') for k in keys] for r in runs])

    def _noise_run_done(self,row):
        self._fill_noise_table(self.noise_worker.runs)
        self._draw_noise_results(self.noise_directory)

    def _draw_noise_results(self,directory):
        experiment,curves=load_noise_experiment(directory)
        self._fill_noise_table(experiment['runs'])
        for plot in (self.noise_std_plot,self.noise_psd_plot,self.noise_allan_plot): plot.clear()
        drives=sorted(set(r['drive'] for r in experiment['runs']))
        seen=set()
        for row,psd,adev in curves:
            color=pg.intColor(drives.index(row['drive']),hues=max(1,len(drives)))
            label=f"{row['drive']:g} FS" if row['drive'] not in seen else None
            seen.add(row['drive'])
            self.noise_std_plot.plot([row['drive']],[row['detrended_std_hz']],pen=None,symbol='o',symbolBrush=color)
            mask=(psd['frequency_hz']>0)&(psd['psd_hz2_per_hz']>0)
            self.noise_psd_plot.plot(psd['frequency_hz'][mask],psd['psd_hz2_per_hz'][mask],pen=color,name=label)
            mask=adev['allan_deviation_hz']>0
            self.noise_allan_plot.plot(adev['tau_s'][mask],adev['allan_deviation_hz'][mask],pen=color,name=label)
        group=[r for r in group_noise_runs(experiment['runs']) if r['complete']]
        if group:
            x=np.array([r['drive'] for r in group]);y=np.array([r['detrended_std_hz_mean'] for r in group])
            self.noise_std_plot.plot(x,y,pen='#333333')
            sd=np.array([r['detrended_std_hz_std'] or 0. for r in group])
            self.noise_std_plot.addItem(pg.ErrorBarItem(x=x,y=y,height=2*sd,beam=.01))
        self.noise_path.setText(str(directory))
        return experiment

    def _noise_finished(self):
        outcome=self.noise_worker.outcome
        self._lock_auto_controls(False);self.noise_stop.setEnabled(False);self._set_auto_drive_indicator(False)
        self.noise_worker=None;self.sweep_worker=None
        try: self._draw_noise_results(self.noise_directory)
        except Exception as exc: self.noise_status.setText(str(exc));return
        self.noise_status.setText(outcome['status']+(' · '+outcome['error'] if outcome['error'] else ''))

    def open_pll_noise_sweep(self,checked=False,*,directory=None):
        if self._auto_busy(): return
        if directory is None: directory=QFileDialog.getExistingDirectory(self,'PLL Noise 저장 실험 열기',str(Path.cwd()))
        if not directory: return
        try:
            experiment=self._draw_noise_results(directory);s=experiment['settings']
            self._restore_validation_settings(s.get('validation_settings',{}))
            self.noise_directory=Path(directory)
            self.noise_drives.setText(', '.join(str(v) for v in s['drives']))
            self.noise_agc.setChecked(s['agc']);self.noise_blank.setChecked(s['blank'])
            self.noise_strategy.setCurrentIndex(self.noise_strategy.findData(s.get('delay_strategy','optimized_peak')))
            self.noise_warmup.setValue(s['warmup_s']);self.noise_duration.setValue(s['record_s'])
            self.noise_repeats.setValue(s['repeats']);self.noise_random.setChecked(s['randomize']);self.noise_seed.setValue(s['seed'])
            self.noise_notes.setText(experiment.get('context',{}).get('notes',''))
            self.noise_status.setText(experiment['status']);self.tabs.setCurrentIndex(self.noise_tab_index)
        except Exception as exc: QMessageBox.warning(self,'PLL Noise 열기 실패',str(exc))
