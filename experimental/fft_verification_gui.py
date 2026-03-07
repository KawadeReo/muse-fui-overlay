"""
自前FFT検証専用GUI
MindMonitor OSCデータとRAW EEGからの自前FFT計算結果を比較検証
スタンドアロンで実行可能
"""
import sys
import threading
import csv
import socket
import math
import time
from datetime import datetime
from typing import Optional, Dict, List
from collections import deque

import numpy as np
from scipy import fft as scipy_fft
from scipy.signal import butter, iirnotch, filtfilt
from pythonosc import dispatcher, osc_server
from noise_detection import create_filtered_noise_detector
import pyqtgraph as pg
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGroupBox, QPushButton, QLineEdit, QLabel, QRadioButton, QButtonGroup,
    QCheckBox
)
from PyQt5.QtCore import Qt, pyqtSignal, QObject, QTimer

# PyQtGraph設定
pg.setConfigOptions(antialias=False)
pg.setConfigOption('background', 'k')
pg.setConfigOption('foreground', 'w')


def get_local_ip() -> str:
    """ローカルIPアドレスを取得"""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "取得失敗"


class RingBuffer:
    """リングバッファ（固定サイズの循環バッファ）"""

    def __init__(self, size: int, channels: int = 1):
        self.size = size
        self.channels = channels
        self.data = np.zeros((channels, size)) if channels > 1 else np.zeros(size)
        self.index = 0
        self.count = 0

    def append(self, value):
        """値を追加"""
        if self.channels > 1:
            for i in range(min(len(value), self.channels)):
                self.data[i, self.index] = value[i]
        else:
            self.data[self.index] = value
        self.index = (self.index + 1) % self.size
        self.count = min(self.count + 1, self.size)

    def get_ordered(self) -> np.ndarray:
        """時系列順に並び替えたデータを取得"""
        if self.count < self.size:
            if self.channels > 1:
                return self.data[:, :self.count]
            return self.data[:self.count]
        return np.roll(self.data, -self.index, axis=-1)


class SignalEmitter(QObject):
    """スレッド間通信用のシグナルエミッター（FFT検証用）"""
    eeg_raw_received = pyqtSignal(object)  # EEG生データ
    band_power_received = pyqtSignal(str, object)  # 帯域パワー (band_name, raw_values)


class FFTProcessor(QObject):
    """RAW EEGからFFTを計算するクラス"""

    # シグナル: 計算結果を通知
    fft_power_calculated = pyqtSignal(dict)  # {band: [ch0, ch1, ch2, ch3]}
    sampling_rate_updated = pyqtSignal(float)  # 測定されたサンプリングレート

    # 定数
    FFT_SIZE = 256  # FFTウィンドウサイズ（1秒分 @256Hz）
    DEFAULT_SAMPLING_RATE = 256.0
    HOP_SIZE = 25  # 約10Hz更新（256Hz / 25 ≈ 10.24Hz）

    # 帯域定義（ローパス45Hz適用後はGammaは30-45Hzに制限）
    BAND_RANGES = {
        'delta': (1, 4),
        'theta': (4, 8),
        'alpha': (8, 13),
        'beta': (13, 30),
        'gamma': (30, 45)  # 45Hz以上はローパスでカット
    }

    # フィルタ設定
    HIGHPASS_CUTOFF = 0.5   # DCドリフト除去（Hz）
    LOWPASS_CUTOFF = 45.0   # 高周波ノイズ除去（Hz）
    NOTCH_FREQ = 60.0       # 電力線ノイズ（60Hz西日本）
    NOTCH_Q = 30.0          # ノッチフィルタのQ値

    def __init__(self, parent=None):
        super().__init__(parent)
        # データバッファ（4チャネル）
        self._buffer = RingBuffer(self.FFT_SIZE, channels=4)
        # ウィンドウ関数（Hanning）を事前計算
        self._window = np.hanning(self.FFT_SIZE)
        # サンプリングレート
        self._sampling_rate = self.DEFAULT_SAMPLING_RATE
        # サンプリングレート計測用
        self._timestamps = deque(maxlen=100)
        # HOP_SIZE毎にFFT計算するためのカウンタ
        self._sample_counter = 0
        # 最後に計算したパワー値
        self._last_powers: Dict[str, List[float]] = {}
        # フィルタ有効フラグ
        self._filter_enabled = True
        # フィルタ係数をキャッシュ
        self._filter_coeffs = None

    def add_sample(self, values: tuple):
        """EEGサンプルを追加し、必要に応じてFFT計算"""
        if len(values) < 4:
            return

        # バッファに追加
        self._buffer.append(values[:4])

        # サンプリングレート計測
        current_time = time.time()
        self._timestamps.append(current_time)
        if len(self._timestamps) >= 2:
            time_span = self._timestamps[-1] - self._timestamps[0]
            if time_span > 0:
                measured_rate = (len(self._timestamps) - 1) / time_span
                # 移動平均で安定化
                self._sampling_rate = 0.95 * self._sampling_rate + 0.05 * measured_rate

        # HOP_SIZE毎にFFT計算
        self._sample_counter += 1
        if self._sample_counter >= self.HOP_SIZE and self._buffer.count >= self.FFT_SIZE:
            self._sample_counter = 0
            powers = self._calculate_fft()
            self._last_powers = powers
            self.fft_power_calculated.emit(powers)

    def _init_filter_coeffs(self, fs: float) -> dict:
        """フィルタ係数を初期化"""
        nyq = fs / 2.0
        coeffs = {}

        # ハイパスフィルタ（DCドリフト除去）
        hp_cutoff = self.HIGHPASS_CUTOFF / nyq
        if hp_cutoff < 1.0:
            coeffs['highpass'] = butter(2, hp_cutoff, btype='high')

        # ローパスフィルタ（高周波ノイズ除去）
        lp_cutoff = self.LOWPASS_CUTOFF / nyq
        if lp_cutoff < 1.0:
            coeffs['lowpass'] = butter(4, lp_cutoff, btype='low')

        # ノッチフィルタ（電力線ノイズ除去）
        notch_freq = self.NOTCH_FREQ / nyq
        if notch_freq < 1.0:
            coeffs['notch'] = iirnotch(notch_freq, self.NOTCH_Q)

        return coeffs

    def _apply_filters(self, data: np.ndarray) -> np.ndarray:
        """フィルタを適用"""
        if not self._filter_enabled:
            return data

        # フィルタ係数を初期化（サンプリングレートが変わった場合に再計算）
        if self._filter_coeffs is None:
            self._filter_coeffs = self._init_filter_coeffs(self._sampling_rate)

        filtered = data.copy()

        # 1. ハイパスフィルタ（DCドリフト除去）
        if 'highpass' in self._filter_coeffs:
            b, a = self._filter_coeffs['highpass']
            for ch in range(filtered.shape[0]):
                filtered[ch] = filtfilt(b, a, filtered[ch])

        # 2. ローパスフィルタ（高周波ノイズ除去）
        if 'lowpass' in self._filter_coeffs:
            b, a = self._filter_coeffs['lowpass']
            for ch in range(filtered.shape[0]):
                filtered[ch] = filtfilt(b, a, filtered[ch])

        # 3. ノッチフィルタ（電力線ノイズ除去）
        if 'notch' in self._filter_coeffs:
            b, a = self._filter_coeffs['notch']
            for ch in range(filtered.shape[0]):
                filtered[ch] = filtfilt(b, a, filtered[ch])

        return filtered

    def set_filter_enabled(self, enabled: bool):
        """フィルタの有効/無効を切り替え"""
        self._filter_enabled = enabled

    def is_filter_enabled(self) -> bool:
        """フィルタが有効かどうか"""
        return self._filter_enabled

    def _calculate_fft(self) -> Dict[str, List[float]]:
        """FFT計算とパワー抽出"""
        data = self._buffer.get_ordered()  # shape: (4, FFT_SIZE)

        # フィルタを適用
        filtered_data = self._apply_filters(data)

        results = {band: [] for band in self.BAND_RANGES}

        # 周波数ビンを計算
        freqs = scipy_fft.rfftfreq(self.FFT_SIZE, 1.0 / self._sampling_rate)

        # ウィンドウ関数のエネルギー補正係数
        window_correction = 1.0 / np.sum(self._window ** 2)

        for ch in range(4):
            # Hanningウィンドウ適用
            windowed = filtered_data[ch] * self._window

            # FFT計算
            fft_result = scipy_fft.rfft(windowed)

            # 正規化されたパワースペクトル密度
            # 1. FFTサイズの2乗で正規化（パーセバルの定理）
            # 2. ウィンドウ関数のエネルギー補正
            psd = (np.abs(fft_result) ** 2) * window_correction / (self.FFT_SIZE ** 2)

            # 各帯域のパワー計算（該当周波数ビンの合計）
            for band, (low, high) in self.BAND_RANGES.items():
                mask = (freqs >= low) & (freqs < high)
                band_power = np.sum(psd[mask])
                results[band].append(float(band_power))

        return results

    def get_sampling_rate(self) -> float:
        """現在のサンプリングレートを取得"""
        return self._sampling_rate

    def get_last_powers(self) -> Dict[str, List[float]]:
        """最後に計算したパワー値を取得"""
        return self._last_powers.copy()

    def reset(self):
        """バッファをリセット"""
        self._buffer = RingBuffer(self.FFT_SIZE, channels=4)
        self._timestamps.clear()
        self._sample_counter = 0
        self._last_powers = {}
        self._filter_coeffs = None  # フィルタ係数も再計算


class OSCReceiverSimple:
    """簡易OSCレシーバー（FFT検証用: EEGと帯域パワーのみ）"""

    # OSCパス定義
    OSC_PATHS = {
        "eeg": "/muse/eeg",
        "delta": "/muse/elements/delta_absolute",
        "theta": "/muse/elements/theta_absolute",
        "alpha": "/muse/elements/alpha_absolute",
        "beta": "/muse/elements/beta_absolute",
        "gamma": "/muse/elements/gamma_absolute",
    }

    def __init__(self, signal_emitter: SignalEmitter):
        self._server: Optional[osc_server.ThreadingOSCUDPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._signal_emitter = signal_emitter

    def _create_handler(self, data_type: str):
        """OSCハンドラーを生成"""
        def handler(address, *args):
            if data_type == "eeg" and len(args) >= 4:
                # EEG生データ
                self._signal_emitter.eeg_raw_received.emit(args[:4])
            elif data_type in ["delta", "theta", "alpha", "beta", "gamma"] and len(args) >= 4:
                # 帯域パワー（OSC値は対数スケール(log10)なので、10^(OSC Value)で元のRaw Powerに変換）
                raw_values = [10 ** v for v in args[:4]]
                self._signal_emitter.band_power_received.emit(data_type, raw_values)
        return handler

    def start(self, host: str, port: int) -> bool:
        """OSCサーバーを開始"""
        if self._server:
            print("[ERROR] サーバーは既に起動しています")
            return False

        disp = dispatcher.Dispatcher()

        # ハンドラーを登録
        for key, path in self.OSC_PATHS.items():
            disp.map(path, self._create_handler(key))

        try:
            self._server = osc_server.ThreadingOSCUDPServer((host, port), disp)
            self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
            self._thread.start()
            local_ip = get_local_ip()
            print(f"[SERVER] OSCサーバー開始: {host}:{port}")
            print(f"[SERVER] Mind MonitorでこのIPを入力: {local_ip}")
            return True
        except Exception as e:
            print(f"[ERROR] サーバー起動失敗: {e}")
            self._server = None
            return False

    def stop(self):
        """OSCサーバーを停止"""
        if self._server:
            self._server.shutdown()
            self._server = None
            print("[SERVER] OSCサーバー停止")

        if self._thread:
            self._thread.join(timeout=1.0)
            self._thread = None

    @property
    def is_running(self) -> bool:
        """サーバーが稼働中かどうか"""
        return self._server is not None


class FFTVerificationMainWindow(QMainWindow):
    """FFT検証メインウィンドウ（スタンドアロン版）"""

    BAND_NAMES = ['delta', 'theta', 'alpha', 'beta', 'gamma']
    BAND_LABELS = ['Delta (1-4Hz)', 'Theta (4-8Hz)', 'Alpha (8-13Hz)', 'Beta (13-30Hz)', 'Gamma (30-100Hz)']
    BAND_COLORS = ['#9B59B6', '#3498DB', '#2ECC71', '#E67E22', '#E74C3C']
    BUFFER_SIZE = 256
    UPDATE_INTERVAL_MS = 100  # 100ms更新

    def __init__(self, parent=None):
        super().__init__(parent)

        # シグナルエミッター
        self._signal_emitter = SignalEmitter()

        # OSCレシーバー
        self._osc_receiver = OSCReceiverSimple(self._signal_emitter)

        # FFTプロセッサ
        self._fft_processor = FFTProcessor()

        # データバッファ（MindMonitor値とFFT値）
        self._mm_buffers = {band: RingBuffer(self.BUFFER_SIZE) for band in self.BAND_NAMES}
        self._fft_buffers = {band: RingBuffer(self.BUFFER_SIZE) for band in self.BAND_NAMES}

        # 現在選択中の帯域
        self._selected_band = 'alpha'

        # 比較モード（False: 通常モード/線形値、True: 比較モード/対数値）
        self._compare_mode = False

        # CSVログ
        self._csv_logging = False
        self._csv_file = None
        self._csv_writer = None

        # ノイズ抑制（フィルタ適用後のデータ用）
        self._noise_detector = create_filtered_noise_detector()
        self._noise_suppression_enabled = False
        self._last_clean_values: Dict[str, float] = {}

        # 更新タイマー
        self._update_timer = QTimer()
        self._update_timer.timeout.connect(self._update_plots)

        self._init_ui()
        self._connect_signals()

    def _init_ui(self):
        """UIを初期化"""
        self.setWindowTitle("自前FFT検証GUI")
        self.setMinimumSize(900, 750)

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        # 接続設定グループ
        conn_group = QGroupBox("OSC接続設定")
        conn_layout = QHBoxLayout(conn_group)

        # IPアドレス表示
        local_ip = get_local_ip()
        ip_label = QLabel(f"このPCのIP: {local_ip}")
        ip_label.setStyleSheet("color: #4ECDC4; font-weight: bold;")
        conn_layout.addWidget(ip_label)

        conn_layout.addWidget(QLabel("ポート:"))
        self._port_input = QLineEdit("5000")
        self._port_input.setMaximumWidth(80)
        conn_layout.addWidget(self._port_input)

        self._start_btn = QPushButton("接続開始")
        self._start_btn.clicked.connect(self._on_start)
        conn_layout.addWidget(self._start_btn)

        self._stop_btn = QPushButton("接続停止")
        self._stop_btn.clicked.connect(self._on_stop)
        self._stop_btn.setEnabled(False)
        conn_layout.addWidget(self._stop_btn)

        conn_layout.addStretch()
        layout.addWidget(conn_group)

        # 情報パネル
        info_layout = QHBoxLayout()
        self._status_label = QLabel("状態: 停止中")
        self._status_label.setStyleSheet("color: #888;")
        info_layout.addWidget(self._status_label)

        self._sampling_rate_label = QLabel("サンプリングレート: -- Hz")
        self._sampling_rate_label.setStyleSheet("color: #4ECDC4; font-weight: bold;")
        info_layout.addWidget(self._sampling_rate_label)
        info_layout.addStretch()
        layout.addLayout(info_layout)

        # 帯域選択ラジオボタン
        band_group = QGroupBox("帯域選択")
        band_layout = QHBoxLayout(band_group)
        self._band_buttons = {}
        self._band_button_group = QButtonGroup(self)
        for i, (band, label, color) in enumerate(zip(self.BAND_NAMES, self.BAND_LABELS, self.BAND_COLORS)):
            rb = QRadioButton(label)
            rb.setStyleSheet(f"color: {color};")
            if band == 'alpha':
                rb.setChecked(True)
            self._band_button_group.addButton(rb, i)
            self._band_buttons[band] = rb
            band_layout.addWidget(rb)
        self._band_button_group.buttonClicked.connect(self._on_band_selected)
        layout.addWidget(band_group)

        # 比較モード設定
        mode_layout = QHBoxLayout()
        self._compare_checkbox = QCheckBox("MindMonitor比較モード（対数スケール）")
        self._compare_checkbox.setChecked(False)
        self._compare_checkbox.stateChanged.connect(self._on_compare_mode_changed)
        self._compare_checkbox.setStyleSheet("color: #FFD700;")
        mode_layout.addWidget(self._compare_checkbox)

        # フィルタ有効チェックボックス
        self._filter_checkbox = QCheckBox("フィルタ (HP0.5Hz, LP45Hz, Notch60Hz)")
        self._filter_checkbox.setChecked(True)  # デフォルト有効
        self._filter_checkbox.stateChanged.connect(self._on_filter_changed)
        self._filter_checkbox.setStyleSheet("color: #4ECDC4;")
        mode_layout.addWidget(self._filter_checkbox)

        # ノイズ抑制チェックボックス
        self._noise_checkbox = QCheckBox("ノイズ抑制")
        self._noise_checkbox.setChecked(False)
        self._noise_checkbox.stateChanged.connect(self._on_noise_suppression_changed)
        self._noise_checkbox.setStyleSheet("color: #FF6B6B;")
        mode_layout.addWidget(self._noise_checkbox)

        # ノイズスコア表示ラベル
        self._noise_score_label = QLabel("ノイズ: -- (閾値: --)")
        self._noise_score_label.setStyleSheet("color: #888;")
        mode_layout.addWidget(self._noise_score_label)

        mode_layout.addStretch()
        layout.addLayout(mode_layout)

        # グラフ
        self._graph_widget = pg.GraphicsLayoutWidget()
        self._graph_widget.setBackground('k')

        # 時系列比較グラフ
        self._plot = self._graph_widget.addPlot(row=0, col=0)
        self._plot.setLabel('left', '帯域パワー (線形)')
        self._plot.setLabel('bottom', 'サンプル')
        self._plot.enableAutoRange(axis='y')
        self._plot.showGrid(y=True, alpha=0.3)
        self._plot.addLegend()

        # MindMonitor値（実線）- 比較モード時のみ表示
        self._mm_curve = self._plot.plot(
            pen=pg.mkPen('#FFFFFF', width=2),
            name='MindMonitor'
        )
        self._mm_curve.setVisible(False)  # 初期は非表示

        # 自前FFT値（実線）
        self._fft_curve = self._plot.plot(
            pen=pg.mkPen('#2ECC71', width=2),
            name='自前FFT'
        )

        layout.addWidget(self._graph_widget)

        # CSVログボタン
        log_layout = QHBoxLayout()
        self._log_btn = QPushButton("CSVログ開始")
        self._log_btn.clicked.connect(self._on_log_btn)
        log_layout.addWidget(self._log_btn)
        self._log_status_label = QLabel("")
        self._log_status_label.setStyleSheet("color: #888;")
        log_layout.addWidget(self._log_status_label)
        log_layout.addStretch()
        layout.addLayout(log_layout)

    def _connect_signals(self):
        """シグナル接続"""
        # RAW EEGをFFTプロセッサに渡す
        self._signal_emitter.eeg_raw_received.connect(self._on_eeg_data)
        # MindMonitorの帯域パワー
        self._signal_emitter.band_power_received.connect(self._on_mm_band_power)
        # FFTプロセッサの結果
        self._fft_processor.fft_power_calculated.connect(self._on_fft_power)

    def _on_start(self):
        """接続開始"""
        try:
            port = int(self._port_input.text())
        except ValueError:
            print("[ERROR] ポート番号が無効です")
            return

        if self._osc_receiver.start("0.0.0.0", port):
            self._start_btn.setEnabled(False)
            self._stop_btn.setEnabled(True)
            self._port_input.setEnabled(False)
            self._status_label.setText(f"状態: 接続中 (ポート: {port})")
            self._status_label.setStyleSheet("color: #2ECC71;")
            self._update_timer.start(self.UPDATE_INTERVAL_MS)

    def _on_stop(self):
        """接続停止"""
        self._osc_receiver.stop()
        self._update_timer.stop()
        self._start_btn.setEnabled(True)
        self._stop_btn.setEnabled(False)
        self._port_input.setEnabled(True)
        self._status_label.setText("状態: 停止中")
        self._status_label.setStyleSheet("color: #888;")
        # FFTプロセッサをリセット
        self._fft_processor.reset()

    def _on_eeg_data(self, values):
        """EEGデータ受信時"""
        self._fft_processor.add_sample(values)
        # サンプリングレート更新
        rate = self._fft_processor.get_sampling_rate()
        self._sampling_rate_label.setText(f"サンプリングレート: {rate:.1f} Hz")

    def _on_mm_band_power(self, band_name: str, values):
        """MindMonitor帯域パワー受信時"""
        # 比較モードでない場合は無視
        if not self._compare_mode:
            return

        if band_name in self._mm_buffers and len(values) >= 4:
            # valuesは既にOSCReceiverSimpleで線形値に変換済み（10^x）
            # 比較モードでは対数スケールで表示するため、再度log10に変換
            avg_linear = sum(values[:4]) / 4.0
            avg_log = math.log10(avg_linear) if avg_linear > 0 else -10
            self._mm_buffers[band_name].append(avg_log)

            # CSVログ
            if self._csv_logging and self._csv_writer:
                timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]
                self._csv_writer.writerow([timestamp, band_name, 'mindmonitor', f"{avg_log:.6f}"])

    def _on_fft_power(self, powers: dict):
        """FFT計算結果受信時"""
        # ノイズ判定用に帯域パワーを辞書形式で準備
        band_powers = {}
        for band, values in powers.items():
            if len(values) >= 4:
                band_powers[band] = sum(values[:4]) / 4.0

        # ノイズ抑制が有効な場合、ノイズ判定を実行
        is_noise = False
        if self._noise_suppression_enabled and band_powers:
            timestamp = time.time()
            is_noise = self._noise_detector.detect(band_powers, timestamp)

            # ノイズスコアラベルを更新
            score = self._noise_detector.last_score
            threshold = self._noise_detector.last_threshold
            if is_noise:
                self._noise_score_label.setText(f"ノイズ: {score:.2f} (閾値: {threshold:.2f})")
                self._noise_score_label.setStyleSheet("color: #E74C3C; font-weight: bold;")
            else:
                self._noise_score_label.setText(f"ノイズ: {score:.2f} (閾値: {threshold:.2f})")
                self._noise_score_label.setStyleSheet("color: #2ECC71;")

        for band, values in powers.items():
            if band in self._fft_buffers and len(values) >= 4:
                # 4チャネルの平均（線形値）
                avg_linear = sum(values[:4]) / 4.0

                if self._compare_mode:
                    # 比較モード: 対数スケールでMindMonitorと比較
                    value = math.log10(avg_linear) if avg_linear > 0 else -10
                else:
                    # 通常モード: 線形値のまま
                    value = avg_linear

                # ノイズ抑制処理
                if self._noise_suppression_enabled:
                    if is_noise:
                        # ノイズ判定時は直前のクリーン値を使用
                        value = self._last_clean_values.get(band, value)
                    else:
                        # クリーンな値を保存
                        self._last_clean_values[band] = value

                self._fft_buffers[band].append(value)

                # CSVログ
                if self._csv_logging and self._csv_writer:
                    timestamp_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]
                    self._csv_writer.writerow([timestamp_str, band, 'fft', f"{value:.6f}"])
                    self._csv_file.flush()

    def _on_band_selected(self, button):
        """帯域選択時"""
        for band, rb in self._band_buttons.items():
            if rb == button:
                self._selected_band = band
                # グラフの色を更新
                color = self.BAND_COLORS[self.BAND_NAMES.index(band)]
                scale_label = 'log10' if self._compare_mode else '線形'
                self._plot.setLabel('left', f'{band.capitalize()} パワー ({scale_label})', color=color)
                break

    def _on_compare_mode_changed(self, state):
        """比較モード切り替え時"""
        self._compare_mode = (state == Qt.Checked)

        # バッファをクリア（スケールが変わるため）
        for band in self.BAND_NAMES:
            self._mm_buffers[band] = RingBuffer(self.BUFFER_SIZE)
            self._fft_buffers[band] = RingBuffer(self.BUFFER_SIZE)

        # Y軸ラベルを更新
        band = self._selected_band
        color = self.BAND_COLORS[self.BAND_NAMES.index(band)]
        scale_label = 'log10' if self._compare_mode else '線形'
        self._plot.setLabel('left', f'{band.capitalize()} パワー ({scale_label})', color=color)

        # MindMonitor曲線の表示/非表示
        self._mm_curve.setVisible(self._compare_mode)

        # FFT曲線のスタイルを変更（比較モード時は破線）
        if self._compare_mode:
            self._fft_curve.setPen(pg.mkPen('#FFD700', width=2, style=Qt.DashLine))
        else:
            self._fft_curve.setPen(pg.mkPen('#2ECC71', width=2))

        print(f"[モード変更] {'比較モード（対数）' if self._compare_mode else '通常モード（線形）'}")

    def _on_filter_changed(self, state):
        """フィルタ切り替え時"""
        enabled = (state == Qt.Checked)
        self._fft_processor.set_filter_enabled(enabled)

        # バッファをクリア（フィルタ変更時は再計算が必要）
        for band in self.BAND_NAMES:
            self._fft_buffers[band] = RingBuffer(self.BUFFER_SIZE)

        print(f"[フィルタ] {'有効' if enabled else '無効'}")

    def _on_noise_suppression_changed(self, state):
        """ノイズ抑制切り替え時"""
        self._noise_suppression_enabled = (state == Qt.Checked)

        # NoiseDetectorをリセット
        self._noise_detector.reset()
        # 直前値バッファをクリア
        self._last_clean_values.clear()

        # ラベルを更新
        if self._noise_suppression_enabled:
            self._noise_score_label.setText("ノイズ: -- (閾値: --)")
            self._noise_score_label.setStyleSheet("color: #888;")
        else:
            self._noise_score_label.setText("ノイズ: -- (閾値: --)")
            self._noise_score_label.setStyleSheet("color: #888;")

        print(f"[ノイズ抑制] {'有効' if self._noise_suppression_enabled else '無効'}")

    def _update_plots(self):
        """グラフを更新"""
        band = self._selected_band

        # MindMonitor値
        mm_data = self._mm_buffers[band].get_ordered()
        if len(mm_data) > 0:
            x_mm = np.arange(len(mm_data))
            self._mm_curve.setData(x_mm, mm_data)

        # FFT値
        fft_data = self._fft_buffers[band].get_ordered()
        if len(fft_data) > 0:
            x_fft = np.arange(len(fft_data))
            self._fft_curve.setData(x_fft, fft_data)

    def _on_log_btn(self):
        """CSVログボタンクリック"""
        if not self._csv_logging:
            # ログ開始
            filename = f"fft_verify_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            self._csv_file = open(filename, 'w', newline='', encoding='utf-8')
            self._csv_writer = csv.writer(self._csv_file)
            self._csv_writer.writerow(['timestamp', 'band', 'source', 'value'])
            self._csv_logging = True
            self._log_btn.setText("CSVログ停止")
            self._log_status_label.setText(f"記録中: {filename}")
            self._log_status_label.setStyleSheet("color: #2ECC71;")
            print(f"[FFT検証] CSVログ開始: {filename}")
        else:
            # ログ停止
            if self._csv_file:
                self._csv_file.close()
                self._csv_file = None
                self._csv_writer = None
            self._csv_logging = False
            self._log_btn.setText("CSVログ開始")
            self._log_status_label.setText("ログ停止")
            self._log_status_label.setStyleSheet("color: #888;")
            print("[FFT検証] CSVログ停止")

    def closeEvent(self, event):
        """ウィンドウを閉じる時"""
        self._update_timer.stop()
        self._osc_receiver.stop()
        if self._csv_file:
            self._csv_file.close()
        event.accept()


def main():
    app = QApplication(sys.argv)
    window = FFTVerificationMainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
