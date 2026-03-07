"""
可視化ウィンドウクラス
"""
import time
from datetime import datetime
from typing import Optional

import numpy as np
import pyqtgraph as pg
import pyqtgraph.opengl as gl
from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGroupBox, QLabel, QGridLayout, QListWidget,
    QSlider, QComboBox, QPushButton
)
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QPainter, QPen, QColor, QRadialGradient

from .core import SignalEmitter, RingBuffer, ComplementaryFilter


class LEDIndicatorWidget(QWidget):
    """LED風の円形インジケーター"""

    def __init__(self, size: int = 24, on_color: str = '#2ECC71',
                 off_color: str = '#555555', parent=None):
        super().__init__(parent)
        self._size = size
        self._on_color = QColor(on_color)
        self._off_color = QColor(off_color)
        self._is_on = False
        self._flash_timer = QTimer()
        self._flash_timer.timeout.connect(self._end_flash)
        self.setFixedSize(size, size)

    def setState(self, on: bool):
        """ON/OFF状態を設定"""
        self._is_on = on
        self.update()

    def setColor(self, color: str):
        """ON時の色を設定"""
        self._on_color = QColor(color)
        self.update()

    def flash(self, duration_ms: int = 500):
        """一時的に点灯"""
        self._is_on = True
        self.update()
        self._flash_timer.start(duration_ms)

    def _end_flash(self):
        """フラッシュ終了"""
        self._flash_timer.stop()
        self._is_on = False
        self.update()

    def paintEvent(self, event):
        """カスタム描画"""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        color = self._on_color if self._is_on else self._off_color

        painter.setPen(QPen(color.darker(150), 2))
        painter.setBrush(color)

        margin = 2
        painter.drawEllipse(margin, margin,
                           self._size - 2 * margin,
                           self._size - 2 * margin)

        if self._is_on:
            gradient = QRadialGradient(
                self._size * 0.3, self._size * 0.3,
                self._size * 0.5
            )
            gradient.setColorAt(0, QColor(255, 255, 255, 100))
            gradient.setColorAt(1, QColor(255, 255, 255, 0))
            painter.setBrush(gradient)
            painter.setPen(Qt.NoPen)
            painter.drawEllipse(margin, margin,
                               self._size - 2 * margin,
                               self._size - 2 * margin)


class EEGVisualizationWindow(QMainWindow):
    """EEGビジュアライゼーション用の別ウィンドウ"""

    CHANNEL_NAMES = ['TP9', 'AF7', 'AF8', 'TP10']
    CHANNEL_COLORS = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']
    BUFFER_SIZE = 512
    UPDATE_INTERVAL_MS = 33

    def __init__(self, signal_emitter: SignalEmitter, parent=None):
        super().__init__(parent)
        self._signal_emitter = signal_emitter

        # データバッファ
        self._eeg_buffer = RingBuffer(self.BUFFER_SIZE, channels=4)

        # 更新タイマー
        self._update_timer = QTimer()
        self._update_timer.timeout.connect(self._update_plots)

        self._init_ui()
        self._connect_signals()

    def _init_ui(self):
        """UIを初期化"""
        self.setWindowTitle("EEG ビジュアライゼーション")
        self.setMinimumSize(800, 600)

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        # EEG波形グラフ
        self._eeg_widget = pg.GraphicsLayoutWidget()
        self._eeg_widget.setBackground('k')
        self._plots = []
        self._curves = []

        for i, (name, color) in enumerate(zip(self.CHANNEL_NAMES, self.CHANNEL_COLORS)):
            plot = self._eeg_widget.addPlot(row=i, col=0)
            plot.setLabel('left', name)
            plot.enableAutoRange(axis='y')
            plot.showGrid(y=True, alpha=0.3)
            plot.setMouseEnabled(x=False, y=False)

            if i < 3:
                plot.hideAxis('bottom')
            else:
                plot.setLabel('bottom', 'サンプル')

            curve = plot.plot(pen=pg.mkPen(color, width=1))
            self._plots.append(plot)
            self._curves.append(curve)

        layout.addWidget(self._eeg_widget)

    def _connect_signals(self):
        """シグナル接続"""
        self._signal_emitter.eeg_raw_received.connect(self._on_eeg_data)

    def _on_eeg_data(self, values):
        """EEGデータ受信時"""
        try:
            if len(values) >= 4:
                self._eeg_buffer.append(values)
        except Exception as e:
            print(f"[ERROR] EEGデータ処理エラー: {e}")

    def _update_plots(self):
        """グラフを更新"""
        data = self._eeg_buffer.get_ordered()
        if data.shape[-1] == 0:
            return

        x = np.arange(data.shape[-1])
        for i, curve in enumerate(self._curves):
            curve.setData(x, data[i])

    def start_update(self):
        """更新タイマーを開始"""
        self._update_timer.start(self.UPDATE_INTERVAL_MS)

    def stop_update(self):
        """更新タイマーを停止"""
        self._update_timer.stop()

    def showEvent(self, event):
        """ウィンドウ表示時"""
        super().showEvent(event)
        self.start_update()

    def hideEvent(self, event):
        """ウィンドウ非表示時"""
        super().hideEvent(event)
        self.stop_update()

    def closeEvent(self, event):
        """ウィンドウを閉じる時"""
        self.stop_update()
        event.accept()


class BandVisualizationWindow(QMainWindow):
    """帯域パワー ビジュアライゼーション用の別ウィンドウ"""

    BAND_NAMES = ['delta', 'theta', 'alpha', 'beta', 'gamma']
    BAND_LABELS = ['Delta (1-4Hz)', 'Theta (4-8Hz)', 'Alpha (8-13Hz)', 'Beta (13-30Hz)', 'Gamma (30-100Hz)']
    BAND_COLORS = ['#9B59B6', '#3498DB', '#2ECC71', '#E67E22', '#E74C3C']
    CHANNEL_NAMES = ['TP9', 'AF7', 'AF8', 'TP10']
    # 線種: 実線、破線、点線、一点鎖線
    LINE_STYLES = [Qt.SolidLine, Qt.DashLine, Qt.DotLine, Qt.DashDotLine]
    BUFFER_SIZE = 256
    UPDATE_INTERVAL_MS = 33

    def __init__(self, signal_emitter: SignalEmitter, parent=None):
        super().__init__(parent)
        self._signal_emitter = signal_emitter

        # データバッファ（各帯域ごとに4チャネル）
        self._band_buffers = {
            band: RingBuffer(self.BUFFER_SIZE, channels=4)
            for band in self.BAND_NAMES
        }

        # 更新タイマー
        self._update_timer = QTimer()
        self._update_timer.timeout.connect(self._update_plots)

        self._init_ui()
        self._connect_signals()

    def _init_ui(self):
        """UIを初期化"""
        self.setWindowTitle("帯域パワー ビジュアライゼーション")
        self.setMinimumSize(900, 700)

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        # 凡例を追加
        legend_layout = QHBoxLayout()
        legend_layout.addWidget(QLabel("チャネル: "))
        for i, (ch_name, style) in enumerate(zip(self.CHANNEL_NAMES, self.LINE_STYLES)):
            label = QLabel(f" {ch_name} ")
            label.setStyleSheet(f"color: white; background-color: #333; padding: 2px 5px;")
            legend_layout.addWidget(label)
        legend_layout.addStretch()
        layout.addLayout(legend_layout)

        # 帯域グラフ
        self._band_widget = pg.GraphicsLayoutWidget()
        self._band_widget.setBackground('k')
        self._plots = {}
        self._curves = {}

        for i, (band, label, color) in enumerate(zip(self.BAND_NAMES, self.BAND_LABELS, self.BAND_COLORS)):
            plot = self._band_widget.addPlot(row=i, col=0)
            plot.setLabel('left', label, color=color)
            plot.enableAutoRange(axis='y')
            plot.showGrid(y=True, alpha=0.3)
            plot.setMouseEnabled(x=False, y=False)

            if i < len(self.BAND_NAMES) - 1:
                plot.hideAxis('bottom')
            else:
                plot.setLabel('bottom', 'サンプル')

            # 各チャネルのカーブを作成（線種で区別）
            curves = []
            for ch_idx, (ch_name, style) in enumerate(zip(self.CHANNEL_NAMES, self.LINE_STYLES)):
                pen = pg.mkPen(color=color, width=1.5, style=style)
                curve = plot.plot(pen=pen, name=ch_name)
                curves.append(curve)

            self._plots[band] = plot
            self._curves[band] = curves

        layout.addWidget(self._band_widget)

    def _connect_signals(self):
        """シグナル接続"""
        self._signal_emitter.band_power_received.connect(self._on_band_data)

    def _on_band_data(self, band_name: str, values):
        """帯域データ受信時"""
        try:
            if band_name in self._band_buffers and len(values) >= 4:
                self._band_buffers[band_name].append(values[:4])
        except Exception as e:
            print(f"[ERROR] 帯域データ処理エラー: {e}")

    def _update_plots(self):
        """グラフを更新"""
        for band in self.BAND_NAMES:
            data = self._band_buffers[band].get_ordered()
            if data.shape[-1] == 0:
                continue

            x = np.arange(data.shape[-1])
            for ch_idx, curve in enumerate(self._curves[band]):
                curve.setData(x, data[ch_idx])

    def start_update(self):
        """更新タイマーを開始"""
        self._update_timer.start(self.UPDATE_INTERVAL_MS)

    def stop_update(self):
        """更新タイマーを停止"""
        self._update_timer.stop()

    def showEvent(self, event):
        """ウィンドウ表示時"""
        super().showEvent(event)
        self.start_update()

    def hideEvent(self, event):
        """ウィンドウ非表示時"""
        super().hideEvent(event)
        self.stop_update()

    def closeEvent(self, event):
        """ウィンドウを閉じる時"""
        self.stop_update()
        event.accept()


class DeviceStatusWindow(QMainWindow):
    """デバイス状態とイベント検知の視覚化ウィンドウ"""

    def __init__(self, signal_emitter: SignalEmitter, parent=None):
        super().__init__(parent)
        self._signal_emitter = signal_emitter
        self._init_ui()
        self._connect_signals()

    def _init_ui(self):
        self.setWindowTitle("イベント検知モニター")
        self.setMinimumSize(400, 300)

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        # イベント検知表示
        event_group = QGroupBox("イベント検知")
        event_layout = QVBoxLayout(event_group)

        indicator_layout = QHBoxLayout()
        blink_layout = QHBoxLayout()
        blink_label = QLabel("瞬目:")
        blink_label.setStyleSheet("color: white;")
        blink_layout.addWidget(blink_label)
        self._blink_indicator = LEDIndicatorWidget(size=24, on_color='#3498DB')
        blink_layout.addWidget(self._blink_indicator)
        indicator_layout.addLayout(blink_layout)

        jaw_layout = QHBoxLayout()
        jaw_label = QLabel("顎クレンチ:")
        jaw_label.setStyleSheet("color: white;")
        jaw_layout.addWidget(jaw_label)
        self._jaw_indicator = LEDIndicatorWidget(size=24, on_color='#E74C3C')
        jaw_layout.addWidget(self._jaw_indicator)
        indicator_layout.addLayout(jaw_layout)
        indicator_layout.addStretch()
        event_layout.addLayout(indicator_layout)

        history_label = QLabel("検知履歴:")
        history_label.setStyleSheet("color: white;")
        event_layout.addWidget(history_label)
        self._event_list = QListWidget()
        self._event_list.setMaximumHeight(150)
        self._event_list.setStyleSheet("""
            QListWidget {
                background-color: #222;
                color: white;
                border: 1px solid #555;
            }
        """)
        event_layout.addWidget(self._event_list)
        layout.addWidget(event_group)
        layout.addStretch()

    def _connect_signals(self):
        self._signal_emitter.blink_received.connect(self._on_blink)
        self._signal_emitter.jaw_clench_received.connect(self._on_jaw_clench)

    def _on_blink(self, detected: bool):
        if detected:
            self._blink_indicator.flash(500)
            self._add_event("瞬目")

    def _on_jaw_clench(self, detected: bool):
        if detected:
            self._jaw_indicator.flash(500)
            self._add_event("顎クレンチ")

    def _add_event(self, event_type: str):
        timestamp = datetime.now().strftime('%H:%M:%S')
        self._event_list.insertItem(0, f"{timestamp} - {event_type}")
        while self._event_list.count() > 20:
            self._event_list.takeItem(self._event_list.count() - 1)


class MotionVisualizationWindow(QMainWindow):
    """モーション（加速度計・ジャイロ）3Dビジュアライゼーションウィンドウ"""

    UPDATE_INTERVAL_MS = 33  # 約30fps
    FILTER_ALPHA = 0.98

    def __init__(self, signal_emitter: SignalEmitter, parent=None):
        super().__init__(parent)
        self._signal_emitter = signal_emitter

        # 姿勢計算用フィルター
        self._filter = ComplementaryFilter(alpha=self.FILTER_ALPHA)

        # 最新のセンサーデータ
        self._acc_data = (0.0, 0.0, 1.0)  # 初期値は静止状態（重力方向）
        self._gyro_data = (0.0, 0.0, 0.0)

        # 更新タイマー
        self._update_timer = QTimer()
        self._update_timer.timeout.connect(self._update_visualization)

        self._init_ui()
        self._connect_signals()

    def _init_ui(self):
        """UIを初期化"""
        self.setWindowTitle("モーション 3Dビジュアライゼーション")
        self.setMinimumSize(900, 600)

        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)

        # 3Dビューポート
        self._gl_widget = gl.GLViewWidget()
        self._gl_widget.setBackgroundColor('k')
        self._gl_widget.setCameraPosition(distance=40, elevation=30, azimuth=45)

        # グリッドを追加
        grid = gl.GLGridItem()
        grid.setSize(20, 20)
        grid.setSpacing(2, 2)
        self._gl_widget.addItem(grid)

        # 座標軸を追加
        axis = gl.GLAxisItem()
        axis.setSize(10, 10, 10)
        self._gl_widget.addItem(axis)

        # デバイスを表す3Dメッシュ（直方体）
        self._device_mesh = self._create_device_mesh()
        self._gl_widget.addItem(self._device_mesh)

        layout.addWidget(self._gl_widget, stretch=3)

        # 数値表示パネル
        info_panel = self._create_info_panel()
        layout.addWidget(info_panel, stretch=1)

    def _create_device_mesh(self):
        """デバイスを表す3Dメッシュを作成"""
        # Museヘッドバンドを模した扁平な直方体
        w, h, d = 4.0, 1.0, 3.0  # 幅、高さ、奥行き

        # 8つの頂点
        verts = np.array([
            [-w, -h, -d], [w, -h, -d], [w, h, -d], [-w, h, -d],  # 背面
            [-w, -h, d], [w, -h, d], [w, h, d], [-w, h, d]       # 前面
        ])

        # 12の三角形（6面 x 2）
        faces = np.array([
            [0, 1, 2], [0, 2, 3],  # 背面
            [4, 6, 5], [4, 7, 6],  # 前面
            [0, 4, 5], [0, 5, 1],  # 底面
            [2, 6, 7], [2, 7, 3],  # 上面
            [0, 3, 7], [0, 7, 4],  # 左面
            [1, 5, 6], [1, 6, 2]   # 右面
        ])

        # 面の色（前面は赤で方向を示す）
        colors = np.array([
            [0.3, 0.3, 0.8, 0.9],  # 背面: 青
            [0.3, 0.3, 0.8, 0.9],
            [0.8, 0.2, 0.2, 0.9],  # 前面: 赤（前方向）
            [0.8, 0.2, 0.2, 0.9],
            [0.3, 0.6, 0.3, 0.9],  # 底面: 緑
            [0.3, 0.6, 0.3, 0.9],
            [0.7, 0.7, 0.3, 0.9],  # 上面: 黄
            [0.7, 0.7, 0.3, 0.9],
            [0.5, 0.3, 0.5, 0.9],  # 左面: 紫
            [0.5, 0.3, 0.5, 0.9],
            [0.3, 0.5, 0.5, 0.9],  # 右面: シアン
            [0.3, 0.5, 0.5, 0.9]
        ])

        mesh = gl.GLMeshItem(
            vertexes=verts,
            faces=faces,
            faceColors=colors,
            smooth=False,
            drawEdges=True,
            edgeColor=(1, 1, 1, 0.5)
        )
        return mesh

    def _create_info_panel(self) -> QWidget:
        """数値表示パネルを作成"""
        panel = QWidget()
        main_layout = QVBoxLayout(panel)

        # 加速度計
        acc_group = QGroupBox("加速度計 (g)")
        acc_layout = QGridLayout(acc_group)
        self._acc_labels = {}
        for i, axis in enumerate(['X', 'Y', 'Z']):
            label = QLabel(f"{axis}:")
            label.setStyleSheet("color: white;")
            value = QLabel("0.000")
            value.setStyleSheet("font-family: monospace; color: #4ECDC4; font-size: 14px;")
            acc_layout.addWidget(label, i, 0)
            acc_layout.addWidget(value, i, 1)
            self._acc_labels[axis] = value
        main_layout.addWidget(acc_group)

        # ジャイロ
        gyro_group = QGroupBox("ジャイロ (deg/s)")
        gyro_layout = QGridLayout(gyro_group)
        self._gyro_labels = {}
        for i, axis in enumerate(['X', 'Y', 'Z']):
            label = QLabel(f"{axis}:")
            label.setStyleSheet("color: white;")
            value = QLabel("0.000")
            value.setStyleSheet("font-family: monospace; color: #FF6B6B; font-size: 14px;")
            gyro_layout.addWidget(label, i, 0)
            gyro_layout.addWidget(value, i, 1)
            self._gyro_labels[axis] = value
        main_layout.addWidget(gyro_group)

        # 姿勢角度
        angle_group = QGroupBox("姿勢角度 (deg)")
        angle_layout = QGridLayout(angle_group)
        self._angle_labels = {}
        for i, angle in enumerate(['Pitch', 'Roll']):
            label = QLabel(f"{angle}:")
            label.setStyleSheet("color: white;")
            value = QLabel("0.0")
            value.setStyleSheet("font-family: monospace; color: #96CEB4; font-size: 16px; font-weight: bold;")
            angle_layout.addWidget(label, i, 0)
            angle_layout.addWidget(value, i, 1)
            self._angle_labels[angle] = value
        main_layout.addWidget(angle_group)

        # 凡例
        legend_group = QGroupBox("3Dモデル凡例")
        legend_layout = QVBoxLayout(legend_group)
        legend_items = [
            ("赤面", "前方向"),
            ("青面", "後方向"),
            ("黄面", "上面"),
            ("緑面", "底面"),
        ]
        for color, desc in legend_items:
            lbl = QLabel(f"{color}: {desc}")
            lbl.setStyleSheet("color: #888; font-size: 11px;")
            legend_layout.addWidget(lbl)
        main_layout.addWidget(legend_group)

        main_layout.addStretch()
        return panel

    def _connect_signals(self):
        """シグナル接続"""
        self._signal_emitter.accelerometer_received.connect(self._on_acc_data)
        self._signal_emitter.gyroscope_received.connect(self._on_gyro_data)

    def _on_acc_data(self, values):
        """加速度計データ受信時"""
        if len(values) >= 3:
            self._acc_data = tuple(values[:3])

    def _on_gyro_data(self, values):
        """ジャイロデータ受信時"""
        if len(values) >= 3:
            self._gyro_data = tuple(values[:3])

    def _update_visualization(self):
        """3Dビジュアライゼーションを更新"""
        current_time = time.time()

        # 相補フィルターで姿勢を計算
        acc_x, acc_y, acc_z = self._acc_data
        gyro_x, gyro_y, gyro_z = self._gyro_data

        pitch, roll = self._filter.update(
            acc_x, acc_y, acc_z,
            gyro_x, gyro_y, gyro_z,
            current_time
        )

        # 3Dオブジェクトの姿勢を更新
        self._device_mesh.resetTransform()
        self._device_mesh.rotate(pitch, 1, 0, 0)  # X軸周りの回転（pitch）
        self._device_mesh.rotate(roll, 0, 1, 0)   # Y軸周りの回転（roll）

        # 数値表示を更新
        self._acc_labels['X'].setText(f"{acc_x:.3f}")
        self._acc_labels['Y'].setText(f"{acc_y:.3f}")
        self._acc_labels['Z'].setText(f"{acc_z:.3f}")

        self._gyro_labels['X'].setText(f"{gyro_x:.3f}")
        self._gyro_labels['Y'].setText(f"{gyro_y:.3f}")
        self._gyro_labels['Z'].setText(f"{gyro_z:.3f}")

        self._angle_labels['Pitch'].setText(f"{pitch:.1f}")
        self._angle_labels['Roll'].setText(f"{roll:.1f}")

    def start_update(self):
        """更新タイマーを開始"""
        self._update_timer.start(self.UPDATE_INTERVAL_MS)

    def stop_update(self):
        """更新タイマーを停止"""
        self._update_timer.stop()

    def showEvent(self, event):
        """ウィンドウ表示時"""
        super().showEvent(event)
        self.start_update()

    def hideEvent(self, event):
        """ウィンドウ非表示時"""
        super().hideEvent(event)
        self.stop_update()

    def closeEvent(self, event):
        """ウィンドウを閉じる時"""
        self.stop_update()
        self._filter.reset()
        event.accept()


class SpectrogramWindow(QMainWindow):
    """EEGスペクトログラム（時系列ヒートマップ）表示ウィンドウ"""

    # パラメータ
    FFT_SIZE = 256          # 1秒分のサンプル（256Hz）
    HOP_SIZE = 25           # 約10Hz更新（256/25 ≈ 10.24回/秒）
    FREQ_MAX = 60           # 表示周波数上限（Hz）
    TIME_COLUMNS = 300      # 30秒分の時間列
    SAMPLING_RATE = 256.0   # サンプリングレート（Hz）
    UPDATE_INTERVAL_MS = 100  # 表示更新間隔（ms）

    CHANNEL_NAMES = ['TP9', 'AF7', 'AF8', 'TP10']
    CHANNEL_INDICES = {name: i for i, name in enumerate(CHANNEL_NAMES)}

    def __init__(self, signal_emitter: SignalEmitter, parent=None):
        super().__init__(parent)
        self._signal_emitter = signal_emitter

        # 現在選択中のチャンネル
        self._current_channel = 1  # デフォルト: AF7

        # EEGデータバッファ（4チャンネル × FFT_SIZE）
        self._eeg_buffer = RingBuffer(self.FFT_SIZE, channels=4)
        self._sample_count = 0  # サンプルカウンター（HOP_SIZE毎にFFT実行）

        # スペクトログラムデータ（周波数ビン × 時間列）
        self._spectrogram_data = np.zeros((self.FREQ_MAX, self.TIME_COLUMNS))

        # FFT用ハニング窓
        self._window = np.hanning(self.FFT_SIZE)

        # カラースケール範囲（dB）
        self._color_min = -40
        self._color_max = 20

        # 更新タイマー
        self._update_timer = QTimer()
        self._update_timer.timeout.connect(self._update_display)

        self._init_ui()
        self._connect_signals()

    def _init_ui(self):
        """UIを初期化"""
        self.setWindowTitle("EEG スペクトログラム")
        self.setMinimumSize(900, 500)

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        # コントロールパネル
        control_layout = QHBoxLayout()

        # チャンネル選択
        ch_label = QLabel("チャンネル:")
        ch_label.setStyleSheet("color: white;")
        control_layout.addWidget(ch_label)

        self._channel_combo = QComboBox()
        self._channel_combo.addItems(self.CHANNEL_NAMES)
        self._channel_combo.setCurrentIndex(self._current_channel)
        self._channel_combo.currentIndexChanged.connect(self._on_channel_changed)
        self._channel_combo.setStyleSheet("""
            QComboBox {
                background-color: #333;
                color: white;
                border: 1px solid #555;
                padding: 4px 8px;
                min-width: 80px;
            }
            QComboBox::drop-down {
                border: none;
            }
            QComboBox QAbstractItemView {
                background-color: #333;
                color: white;
                selection-background-color: #555;
            }
        """)
        control_layout.addWidget(self._channel_combo)

        control_layout.addSpacing(20)

        # カラースケール調整
        scale_label = QLabel("カラースケール (dB):")
        scale_label.setStyleSheet("color: white;")
        control_layout.addWidget(scale_label)

        self._min_slider = QSlider(Qt.Horizontal)
        self._min_slider.setMinimum(-80)
        self._min_slider.setMaximum(0)
        self._min_slider.setValue(self._color_min)
        self._min_slider.setMaximumWidth(100)
        self._min_slider.valueChanged.connect(self._on_scale_changed)
        control_layout.addWidget(self._min_slider)

        self._min_label = QLabel(f"{self._color_min}")
        self._min_label.setStyleSheet("color: #888; min-width: 30px;")
        control_layout.addWidget(self._min_label)

        to_label = QLabel("〜")
        to_label.setStyleSheet("color: white;")
        control_layout.addWidget(to_label)

        self._max_slider = QSlider(Qt.Horizontal)
        self._max_slider.setMinimum(-20)
        self._max_slider.setMaximum(40)
        self._max_slider.setValue(self._color_max)
        self._max_slider.setMaximumWidth(100)
        self._max_slider.valueChanged.connect(self._on_scale_changed)
        control_layout.addWidget(self._max_slider)

        self._max_label = QLabel(f"{self._color_max}")
        self._max_label.setStyleSheet("color: #888; min-width: 30px;")
        control_layout.addWidget(self._max_label)

        control_layout.addSpacing(20)

        # クリアボタン
        clear_btn = QPushButton("クリア")
        clear_btn.clicked.connect(self._clear_spectrogram)
        control_layout.addWidget(clear_btn)

        control_layout.addStretch()
        layout.addLayout(control_layout)

        # スペクトログラム表示
        self._plot_widget = pg.GraphicsLayoutWidget()
        self._plot_widget.setBackground('k')

        self._plot = self._plot_widget.addPlot()
        self._plot.setLabel('left', '周波数 (Hz)')
        self._plot.setLabel('bottom', '時間 (秒)')
        self._plot.setMouseEnabled(x=False, y=False)

        # カラーマップ設定（緑-黄-赤系、Mind Monitor風）
        colors = [
            (0, 0, 100),      # 暗い青
            (0, 100, 0),      # 緑
            (100, 255, 0),    # 黄緑
            (255, 255, 0),    # 黄
            (255, 128, 0),    # オレンジ
            (255, 0, 0),      # 赤
        ]
        positions = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        self._colormap = pg.ColorMap(positions, colors)

        # ImageItem（ヒートマップ表示用）
        self._image_item = pg.ImageItem()
        self._plot.addItem(self._image_item)

        # カラーバーを追加
        self._colorbar = pg.ColorBarItem(
            values=(self._color_min, self._color_max),
            colorMap=self._colormap,
            label='Power (dB)'
        )
        self._colorbar.setImageItem(self._image_item)

        # 軸スケール設定
        self._update_axis_scale()

        layout.addWidget(self._plot_widget)

        # 周波数帯域のラベル
        band_layout = QHBoxLayout()
        bands = [
            ("Delta", "1-4Hz", "#9B59B6"),
            ("Theta", "4-8Hz", "#3498DB"),
            ("Alpha", "8-13Hz", "#2ECC71"),
            ("Beta", "13-30Hz", "#E67E22"),
            ("Gamma", "30-60Hz", "#E74C3C"),
        ]
        for name, freq, color in bands:
            lbl = QLabel(f"■ {name} ({freq})")
            lbl.setStyleSheet(f"color: {color}; font-size: 11px;")
            band_layout.addWidget(lbl)
        band_layout.addStretch()
        layout.addLayout(band_layout)

    def _update_axis_scale(self):
        """軸スケールを更新"""
        # X軸: 時間（秒）、右が現在
        time_range = self.TIME_COLUMNS * self.HOP_SIZE / self.SAMPLING_RATE
        self._plot.setXRange(0, time_range, padding=0)
        # Y軸: 周波数（Hz）
        self._plot.setYRange(0, self.FREQ_MAX, padding=0)

    def _connect_signals(self):
        """シグナル接続"""
        self._signal_emitter.eeg_raw_received.connect(self._on_eeg_data)

    def _on_eeg_data(self, values):
        """EEGデータ受信時"""
        try:
            if len(values) >= 4:
                self._eeg_buffer.append(values[:4])
                self._sample_count += 1

                # HOP_SIZE毎にFFT計算
                if self._sample_count >= self.HOP_SIZE:
                    self._sample_count = 0
                    self._compute_and_update_fft()
        except Exception as e:
            print(f"[ERROR] スペクトログラムデータ処理エラー: {e}")

    def _compute_and_update_fft(self):
        """FFTを計算してスペクトログラムを更新"""
        data = self._eeg_buffer.get_ordered()
        if data.shape[-1] < self.FFT_SIZE:
            return

        # 選択中のチャンネルのデータを取得
        channel_data = data[self._current_channel, -self.FFT_SIZE:]

        # ハニング窓を適用
        windowed = channel_data * self._window

        # FFT計算
        fft_result = np.fft.rfft(windowed)

        # パワースペクトル（dB）
        power = np.abs(fft_result) ** 2
        power_db = 10 * np.log10(power + 1e-10)

        # 1-60Hzの範囲を抽出（周波数分解能: 1Hz）
        freq_bins = power_db[1:self.FREQ_MAX + 1]

        # スペクトログラムを左にシフトして新しい列を追加
        self._spectrogram_data = np.roll(self._spectrogram_data, -1, axis=1)
        self._spectrogram_data[:, -1] = freq_bins

    def _update_display(self):
        """表示を更新"""
        # スペクトログラムを画像として表示
        # ImageItemは(width, height)の順で表示するため転置
        display_data = self._spectrogram_data.T

        # カラースケールを適用
        self._image_item.setImage(
            display_data,
            levels=(self._color_min, self._color_max)
        )

        # 画像のスケールを設定
        time_scale = self.HOP_SIZE / self.SAMPLING_RATE
        self._image_item.setRect(0, 0, self.TIME_COLUMNS * time_scale, self.FREQ_MAX)

    def _on_channel_changed(self, index: int):
        """チャンネル変更時"""
        self._current_channel = index
        self._clear_spectrogram()
        print(f"[Spectrogram] チャンネル変更: {self.CHANNEL_NAMES[index]}")

    def _on_scale_changed(self):
        """カラースケール変更時"""
        self._color_min = self._min_slider.value()
        self._color_max = self._max_slider.value()
        self._min_label.setText(f"{self._color_min}")
        self._max_label.setText(f"{self._color_max}")
        self._colorbar.setLevels((self._color_min, self._color_max))

    def _clear_spectrogram(self):
        """スペクトログラムをクリア"""
        self._spectrogram_data = np.zeros((self.FREQ_MAX, self.TIME_COLUMNS))
        self._sample_count = 0

    def start_update(self):
        """更新タイマーを開始"""
        self._update_timer.start(self.UPDATE_INTERVAL_MS)

    def stop_update(self):
        """更新タイマーを停止"""
        self._update_timer.stop()

    def showEvent(self, event):
        """ウィンドウ表示時"""
        super().showEvent(event)
        self.start_update()

    def hideEvent(self, event):
        """ウィンドウ非表示時"""
        super().hideEvent(event)
        self.stop_update()

    def closeEvent(self, event):
        """ウィンドウを閉じる時"""
        self.stop_update()
        event.accept()
