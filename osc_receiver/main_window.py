"""
メインウィンドウ
"""
import webbrowser
from typing import Optional, Dict

from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGroupBox, QCheckBox, QPushButton, QLineEdit, QLabel,
    QGridLayout, QSlider, QComboBox, QProgressBar
)
from PyQt5.QtCore import Qt

from .constants import OSC_DATA_TYPES, get_local_ip
from .core import SignalEmitter
from .communication import OSCReceiver, WebSocketBridge
from .windows import (
    EEGVisualizationWindow, BandVisualizationWindow,
    DeviceStatusWindow, MotionVisualizationWindow, SpectrogramWindow
)


class MainWindow(QMainWindow):
    """メインウィンドウ"""

    def __init__(self):
        super().__init__()
        self._signal_emitter = SignalEmitter()
        self._receiver = OSCReceiver(self._signal_emitter)
        self._checkboxes: Dict[str, QCheckBox] = {}
        self._viz_window: Optional[EEGVisualizationWindow] = None
        self._band_viz_window: Optional[BandVisualizationWindow] = None
        self._device_status_window: Optional[DeviceStatusWindow] = None
        self._motion_viz_window: Optional[MotionVisualizationWindow] = None
        self._spectrogram_window: Optional[SpectrogramWindow] = None
        self._ws_bridge: Optional[WebSocketBridge] = None

        self._init_ui()

    def _init_ui(self):
        """UIを初期化"""
        self.setWindowTitle("Mind Monitor OSC Receiver")
        self.setMinimumWidth(400)

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)

        # 接続設定
        conn_group = QGroupBox("接続設定")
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

        # ログ設定
        log_layout = QHBoxLayout()
        self._log_checkbox = QCheckBox("ログをファイルに保存")
        self._log_checkbox.stateChanged.connect(self._on_log_changed)
        log_layout.addWidget(self._log_checkbox)
        log_layout.addStretch()
        layout.addLayout(log_layout)

        # OBSオーバーレイ設定
        ws_group = QGroupBox("OBS オーバーレイ設定")
        ws_layout = QVBoxLayout(ws_group)

        # WebSocket ON/OFF + ポート
        ws_enable_layout = QHBoxLayout()
        self._ws_checkbox = QCheckBox("WebSocketサーバーを有効化")
        self._ws_checkbox.stateChanged.connect(self._on_ws_changed)
        ws_enable_layout.addWidget(self._ws_checkbox)

        ws_port_label = QLabel("ポート:")
        self._ws_port_input = QLineEdit("8765")
        self._ws_port_input.setMaximumWidth(80)
        ws_enable_layout.addWidget(ws_port_label)
        ws_enable_layout.addWidget(self._ws_port_input)

        self._ws_status_label = QLabel("")
        self._ws_status_label.setStyleSheet("color: #888;")
        ws_enable_layout.addWidget(self._ws_status_label)

        # ブラウザで開くボタン
        self._open_browser_btn = QPushButton("ブラウザで開く")
        self._open_browser_btn.clicked.connect(self._on_open_browser)
        self._open_browser_btn.setEnabled(False)
        ws_enable_layout.addWidget(self._open_browser_btn)

        ws_enable_layout.addStretch()
        ws_layout.addLayout(ws_enable_layout)

        # 移動平均設定
        ma_layout = QHBoxLayout()
        ma_label = QLabel("移動平均 (秒):")
        self._ma_slider = QSlider(Qt.Horizontal)
        self._ma_slider.setMinimum(0)   # 0.0秒
        self._ma_slider.setMaximum(40)  # 4.0秒
        self._ma_slider.setValue(1)     # 0.1秒（デフォルト）
        self._ma_slider.setTickPosition(QSlider.TicksBelow)
        self._ma_slider.setTickInterval(5)
        self._ma_slider.valueChanged.connect(self._on_ma_changed)
        self._ma_value_label = QLabel("0.1")
        self._ma_value_label.setMinimumWidth(30)
        ma_layout.addWidget(ma_label)
        ma_layout.addWidget(self._ma_slider)
        ma_layout.addWidget(self._ma_value_label)
        ma_layout.addStretch()
        ws_layout.addLayout(ma_layout)

        # Delta波除外設定
        delta_layout = QHBoxLayout()
        self._delta_exclude_checkbox = QCheckBox("相対パワー計算からDelta波を除外")
        self._delta_exclude_checkbox.stateChanged.connect(self._on_delta_exclude_changed)
        self._delta_exclude_checkbox.setChecked(True)
        delta_layout.addWidget(self._delta_exclude_checkbox)
        delta_layout.addStretch()
        ws_layout.addLayout(delta_layout)

        # ノイズクレンジング設定
        noise_layout = QHBoxLayout()
        self._noise_cleansing_checkbox = QCheckBox("ノイズクレンジング (Delta閾値超え)")
        self._noise_cleansing_checkbox.setChecked(False)
        self._noise_cleansing_checkbox.stateChanged.connect(self._on_noise_cleansing_changed)
        noise_layout.addWidget(self._noise_cleansing_checkbox)
        noise_layout.addStretch()
        ws_layout.addLayout(noise_layout)

        # ソリッドモード設定（リング背景を塗りつぶし）
        solid_layout = QHBoxLayout()
        self._solid_rings_checkbox = QCheckBox("リング背景を塗りつぶし (マップ隠し用)")
        self._solid_rings_checkbox.stateChanged.connect(self._on_solid_rings_changed)
        self._solid_rings_checkbox.setChecked(True)
        self._solid_rings_checkbox.setEnabled(False)  # WebSocket有効時のみ使用可能
        solid_layout.addWidget(self._solid_rings_checkbox)
        solid_layout.addStretch()
        ws_layout.addLayout(solid_layout)

        # Delta閾値スライダー（実数値: 0.1〜10.0）
        threshold_layout = QHBoxLayout()
        threshold_label = QLabel("Delta閾値:")
        self._threshold_slider = QSlider(Qt.Horizontal)
        self._threshold_slider.setMinimum(1)    # 0.1
        self._threshold_slider.setMaximum(100)  # 10.0
        self._threshold_slider.setValue(10)     # 1.0
        self._threshold_slider.setTickPosition(QSlider.TicksBelow)
        self._threshold_slider.setTickInterval(10)
        self._threshold_slider.valueChanged.connect(self._on_threshold_changed)
        self._threshold_slider.setEnabled(False)
        self._threshold_value_label = QLabel("1.0")
        self._threshold_value_label.setMinimumWidth(40)
        threshold_layout.addWidget(threshold_label)
        threshold_layout.addWidget(self._threshold_slider)
        threshold_layout.addWidget(self._threshold_value_label)
        threshold_layout.addStretch()
        ws_layout.addLayout(threshold_layout)

        # ベースライン測定設定
        baseline_layout = QHBoxLayout()

        # 測定ボタン
        self._baseline_btn = QPushButton("ベースライン測定")
        self._baseline_btn.clicked.connect(self._on_baseline_btn)
        self._baseline_btn.setEnabled(False)  # WebSocket有効時のみ使用可能
        baseline_layout.addWidget(self._baseline_btn)

        # 測定時間選択
        baseline_duration_label = QLabel("測定時間:")
        self._baseline_duration_combo = QComboBox()
        self._baseline_duration_combo.addItems(["15秒", "30秒", "60秒"])
        self._baseline_duration_combo.setCurrentIndex(1)  # デフォルト30秒
        baseline_layout.addWidget(baseline_duration_label)
        baseline_layout.addWidget(self._baseline_duration_combo)

        # プログレスバー
        self._baseline_progress = QProgressBar()
        self._baseline_progress.setMinimum(0)
        self._baseline_progress.setMaximum(100)
        self._baseline_progress.setValue(0)
        self._baseline_progress.setTextVisible(True)
        self._baseline_progress.setFormat("待機中")
        self._baseline_progress.setMaximumWidth(150)
        baseline_layout.addWidget(self._baseline_progress)

        # ベースライン値表示
        self._baseline_value_label = QLabel("ベースライン: 未測定")
        self._baseline_value_label.setStyleSheet("color: #888;")
        baseline_layout.addWidget(self._baseline_value_label)

        # クリアボタン
        self._baseline_clear_btn = QPushButton("クリア")
        self._baseline_clear_btn.clicked.connect(self._on_baseline_clear)
        self._baseline_clear_btn.setEnabled(False)
        baseline_layout.addWidget(self._baseline_clear_btn)

        baseline_layout.addStretch()
        ws_layout.addLayout(baseline_layout)

        layout.addWidget(ws_group)

        # 表示ボタン
        viz_layout = QHBoxLayout()
        self._viz_btn = QPushButton("EEG表示")
        self._viz_btn.clicked.connect(self._on_viz_btn)
        viz_layout.addWidget(self._viz_btn)

        self._band_viz_btn = QPushButton("帯域表示")
        self._band_viz_btn.clicked.connect(self._on_band_viz_btn)
        viz_layout.addWidget(self._band_viz_btn)

        self._device_status_btn = QPushButton("イベント検知")
        self._device_status_btn.clicked.connect(self._on_device_status_btn)
        viz_layout.addWidget(self._device_status_btn)

        self._motion_viz_btn = QPushButton("モーション表示")
        self._motion_viz_btn.clicked.connect(self._on_motion_viz_btn)
        viz_layout.addWidget(self._motion_viz_btn)

        self._spectrogram_btn = QPushButton("スペクトログラム")
        self._spectrogram_btn.clicked.connect(self._on_spectrogram_btn)
        viz_layout.addWidget(self._spectrogram_btn)

        viz_layout.addStretch()
        layout.addLayout(viz_layout)

        # データタイプをカテゴリごとにグループ化
        categories = {}
        for key, config in OSC_DATA_TYPES.items():
            cat = config["category"]
            if cat not in categories:
                categories[cat] = []
            categories[cat].append((key, config))

        # 各カテゴリのグループを作成
        for cat_name, items in categories.items():
            group = QGroupBox(cat_name)
            grid = QGridLayout(group)

            for i, (key, config) in enumerate(items):
                cb = QCheckBox(config["name"])
                cb.setChecked(config["default"])
                cb.stateChanged.connect(lambda state, k=key: self._on_checkbox_changed(k, state))
                self._checkboxes[key] = cb
                grid.addWidget(cb, i // 3, i % 3)

            layout.addWidget(group)

        # ステータス
        self._status_label = QLabel("状態: 停止中")
        layout.addWidget(self._status_label)

        layout.addStretch()

    def _on_start(self):
        """接続開始"""
        try:
            port = int(self._port_input.text())
        except ValueError:
            print("[ERROR] ポート番号が無効です")
            return

        self._receiver.start("0.0.0.0", port)
        self._start_btn.setEnabled(False)
        self._stop_btn.setEnabled(True)
        self._port_input.setEnabled(False)
        self._status_label.setText(f"状態: 接続中 (ポート: {port})")

    def _on_stop(self):
        """接続停止"""
        self._receiver.stop()
        self._start_btn.setEnabled(True)
        self._stop_btn.setEnabled(False)
        self._port_input.setEnabled(True)
        self._status_label.setText("状態: 停止中")

    def _on_checkbox_changed(self, data_type: str, state: int):
        """チェックボックスの状態変更"""
        enabled = state == Qt.Checked
        self._receiver.set_enabled(data_type, enabled)
        status = "ON" if enabled else "OFF"
        print(f"[CONFIG] {data_type}: {status}")

    def _on_log_changed(self, state: int):
        """ログ保存の状態変更"""
        enabled = state == Qt.Checked
        self._receiver.set_log_enabled(enabled)

    def _on_ws_changed(self, state: int):
        """WebSocketサーバーの状態変更"""
        enabled = state == Qt.Checked
        if enabled:
            try:
                port = int(self._ws_port_input.text())
            except ValueError:
                port = 8765
            self._ws_bridge = WebSocketBridge(self._signal_emitter, port=port)
            ma_seconds = self._ma_slider.value() / 10.0
            self._ws_bridge.set_moving_average_seconds(ma_seconds)
            # 現在のチェックボックス状態を適用
            self._ws_bridge.set_exclude_delta(self._delta_exclude_checkbox.isChecked())
            self._ws_bridge.set_solid_rings(self._solid_rings_checkbox.isChecked())
            self._ws_bridge.start()

            # エラーチェック
            if self._ws_bridge.error:
                error_msg = self._ws_bridge.error
                self._ws_status_label.setText(f"エラー: {error_msg}")
                self._ws_status_label.setStyleSheet("color: #E74C3C;")  # 赤色
                self._ws_bridge.stop()
                self._ws_bridge = None
                self._ws_checkbox.blockSignals(True)
                self._ws_checkbox.setChecked(False)
                self._ws_checkbox.blockSignals(False)
                print(f"[WebSocket] エラー: {error_msg}")
                return

            self._ws_port_input.setEnabled(False)
            self._ws_status_label.setText(f"ws://localhost:{port}/ws")
            self._ws_status_label.setStyleSheet("color: #2ECC71;")  # 緑色
            self._open_browser_btn.setEnabled(True)
            # ベースライン関連シグナル接続
            self._ws_bridge.baseline_progress_updated.connect(self._on_baseline_progress)
            self._ws_bridge.baseline_completed.connect(self._on_baseline_completed)
            self._baseline_btn.setEnabled(True)
            self._solid_rings_checkbox.setEnabled(True)
            print(f"[WebSocket] ブリッジ開始 (ポート: {port})")
        else:
            if self._ws_bridge:
                self._ws_bridge.stop()
                self._ws_bridge = None
            self._ws_port_input.setEnabled(True)
            self._ws_status_label.setText("")
            self._ws_status_label.setStyleSheet("color: #888;")
            self._open_browser_btn.setEnabled(False)
            # ベースライン関連UIを無効化
            self._baseline_btn.setEnabled(False)
            self._baseline_clear_btn.setEnabled(False)
            self._baseline_progress.setValue(0)
            self._baseline_progress.setFormat("待機中")
            self._solid_rings_checkbox.setEnabled(False)
            print("[WebSocket] ブリッジ停止")

    def _on_ma_changed(self, value: int):
        """移動平均スライダーの値変更"""
        seconds = value / 10.0
        self._ma_value_label.setText(f"{seconds:.1f}")
        if self._ws_bridge:
            self._ws_bridge.set_moving_average_seconds(seconds)

    def _on_delta_exclude_changed(self, state: int):
        """Delta波除外チェックボックスの状態変更"""
        exclude = state == Qt.Checked
        if self._ws_bridge:
            self._ws_bridge.set_exclude_delta(exclude)
        print(f"[CONFIG] Delta波除外: {'ON' if exclude else 'OFF'}")

    def _on_noise_cleansing_changed(self, state: int):
        """ノイズクレンジングチェックボックスの状態変更"""
        enabled = state == Qt.Checked
        self._threshold_slider.setEnabled(enabled)
        if self._ws_bridge:
            self._ws_bridge.set_noise_cleansing_enabled(enabled)
        print(f"[CONFIG] ノイズクレンジング: {'ON' if enabled else 'OFF'}")

    def _on_solid_rings_changed(self, state: int):
        """ソリッドモードチェックボックスの状態変更"""
        enabled = state == Qt.Checked
        if self._ws_bridge:
            self._ws_bridge.set_solid_rings(enabled)
        print(f"[CONFIG] リング背景塗りつぶし: {'ON' if enabled else 'OFF'}")

    def _on_threshold_changed(self, value: int):
        """Delta閾値スライダーの値変更"""
        threshold = value / 10.0  # スライダー値を実数に変換
        self._threshold_value_label.setText(f"{threshold:.1f}")
        if self._ws_bridge:
            self._ws_bridge.set_delta_threshold(threshold)

    def _on_baseline_btn(self) -> None:
        """ベースライン測定ボタンクリック"""
        if not self._ws_bridge:
            return

        if self._ws_bridge.is_measuring_baseline():
            # 測定中なら停止
            self._ws_bridge.stop_baseline_measurement()
            self._baseline_btn.setText("ベースライン測定")
            self._baseline_progress.setFormat("キャンセル")
        else:
            # 測定開始
            try:
                duration_text = self._baseline_duration_combo.currentText()
                duration = int(duration_text.replace("秒", ""))
            except (ValueError, AttributeError):
                duration = 30  # デフォルト値
            self._ws_bridge.start_baseline_measurement(float(duration))
            self._baseline_btn.setText("測定停止")
            self._baseline_progress.setValue(0)
            self._baseline_progress.setFormat("測定中... %p%")

    def _on_baseline_progress(self, progress: float):
        """ベースライン測定進捗更新"""
        self._baseline_progress.setValue(int(progress))

    def _on_baseline_completed(self, baseline: float):
        """ベースライン測定完了"""
        self._baseline_btn.setText("ベースライン測定")
        self._baseline_progress.setValue(100)
        self._baseline_progress.setFormat("完了")
        self._baseline_value_label.setText(f"ベースライン: {baseline:.3f}")
        self._baseline_value_label.setStyleSheet("color: #2ECC71;")
        self._baseline_clear_btn.setEnabled(True)
        print(f"[Baseline] 測定完了: {baseline:.3f}")

    def _on_baseline_clear(self):
        """ベースラインクリア"""
        if self._ws_bridge:
            self._ws_bridge.clear_baseline()
        self._baseline_value_label.setText("ベースライン: 未測定")
        self._baseline_value_label.setStyleSheet("color: #888;")
        self._baseline_progress.setValue(0)
        self._baseline_progress.setFormat("待機中")
        self._baseline_clear_btn.setEnabled(False)

    def _on_open_browser(self):
        """ブラウザでオーバーレイ一覧を開く"""
        try:
            port = int(self._ws_port_input.text())
        except ValueError:
            port = 8765
        url = f"http://localhost:{port}/"
        webbrowser.open(url)
        print(f"[Browser] オーバーレイ一覧を開きました: {url}")

    def _on_viz_btn(self):
        """EEG表示ボタンクリック時"""
        self._show_viz_window()

    def _on_band_viz_btn(self):
        """帯域表示ボタンクリック時"""
        self._show_band_viz_window()

    def _on_device_status_btn(self):
        """デバイス状態ボタンクリック時"""
        self._show_device_status_window()

    def _on_motion_viz_btn(self):
        """モーション表示ボタンクリック時"""
        self._show_motion_viz_window()

    def _on_spectrogram_btn(self):
        """スペクトログラムボタンクリック時"""
        self._show_spectrogram_window()

    def _show_viz_window(self):
        """ビジュアライゼーションウィンドウを表示"""
        if self._viz_window is None:
            self._viz_window = EEGVisualizationWindow(self._signal_emitter)
        self._viz_window.show()
        self._viz_window.raise_()
        self._viz_window.activateWindow()

    def _show_band_viz_window(self):
        """帯域パワー ビジュアライゼーションウィンドウを表示"""
        if self._band_viz_window is None:
            self._band_viz_window = BandVisualizationWindow(self._signal_emitter)
        self._band_viz_window.show()
        self._band_viz_window.raise_()
        self._band_viz_window.activateWindow()

    def _show_device_status_window(self):
        """デバイス状態ウィンドウを表示"""
        if self._device_status_window is None:
            self._device_status_window = DeviceStatusWindow(self._signal_emitter)
        self._device_status_window.show()
        self._device_status_window.raise_()
        self._device_status_window.activateWindow()

    def _show_motion_viz_window(self):
        """モーション 3Dビジュアライゼーションウィンドウを表示"""
        if self._motion_viz_window is None:
            self._motion_viz_window = MotionVisualizationWindow(self._signal_emitter)
        self._motion_viz_window.show()
        self._motion_viz_window.raise_()
        self._motion_viz_window.activateWindow()

    def _show_spectrogram_window(self):
        """スペクトログラムウィンドウを表示"""
        if self._spectrogram_window is None:
            self._spectrogram_window = SpectrogramWindow(self._signal_emitter)
        self._spectrogram_window.show()
        self._spectrogram_window.raise_()
        self._spectrogram_window.activateWindow()

    def closeEvent(self, event):
        """ウィンドウを閉じる時"""
        self._receiver.stop()
        if self._ws_bridge is not None:
            self._ws_bridge.stop()
        if self._viz_window is not None:
            self._viz_window.close()
        if self._band_viz_window is not None:
            self._band_viz_window.close()
        if self._device_status_window is not None:
            self._device_status_window.close()
        if self._motion_viz_window is not None:
            self._motion_viz_window.close()
        if self._spectrogram_window is not None:
            self._spectrogram_window.close()
        event.accept()
