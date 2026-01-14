"""
OBS用 EEGオーバーレイ
PyQtGraphで高速描画、クロマキー対応
ニューロフィードバック実験用のリアルタイムモニタリング

使い方:
    python muse_obs_overlay.py --port 5000

表示指標（目標.mdに対応）:
    - Theta: 注意散漫 → 低いほど良い
    - Alpha: 処理モード → バランスが大事
    - Beta/SMR: 静止集中 → 高いほど良い

OBS設定:
    1. ウィンドウキャプチャでこのウィンドウを選択
    2. フィルタ「クロマキー」を追加（色: #00FF00）
"""

import sys
import threading
from collections import deque
import numpy as np
from pythonosc import dispatcher, osc_server

from PyQt5 import QtWidgets, QtCore, QtGui
import pyqtgraph as pg

# 設定
PORT = 5000
WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 360
CHROMA_KEY_COLOR = "#00FF00"  # クロマキー用緑
MAX_EEG_POINTS = 500  # 約5秒分 (256Hz想定)
UPDATE_INTERVAL_MS = 16  # 約60fps

# チャネル色
CHANNEL_COLORS = {
    "TP9": "#FF6B6B",  # 赤
    "AF7": "#4ECDC4",  # シアン
    "AF8": "#45B7D1",  # 青
    "TP10": "#96CEB4",  # 緑
}

# 目標.mdに対応した帯域色（クロマキー緑背景で見える色）
BAND_COLORS = {
    "theta": "#9B59B6",  # 紫（低減目標）
    "alpha": "#FFFFFF",  # 白（バランス）※緑背景で見えるように
    "beta": "#F1C40F",   # 黄（増加目標）
}


class OutlinedLabel(QtWidgets.QWidget):
    """縁取り付きラベル（クロマキー対応）"""

    def __init__(self, text: str = "", color: str = "#FFFFFF", parent=None):
        super().__init__(parent)
        self._text = text
        self._color = QtGui.QColor(color)
        self._outline_color = QtGui.QColor("#000000")
        self._outline_width = 3
        self._font = QtGui.QFont("Arial", 28, QtGui.QFont.Bold)
        self.setMinimumHeight(80)

    def setText(self, text: str):
        self._text = text
        self.update()

    def setColor(self, color: str):
        self._color = QtGui.QColor(color)
        self.update()

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.setFont(self._font)

        # 背景をクロマキー緑で塗る
        painter.fillRect(self.rect(), QtGui.QColor(CHROMA_KEY_COLOR))

        # テキストの描画位置を計算
        rect = self.rect()

        # 縁取り（黒）を描画
        pen = QtGui.QPen(self._outline_color)
        pen.setWidth(self._outline_width)
        painter.setPen(pen)

        path = QtGui.QPainterPath()
        path.addText(0, 0, self._font, self._text)

        # テキストを中央に配置
        bounds = path.boundingRect()
        x = (rect.width() - bounds.width()) / 2 - bounds.x()
        y = (rect.height() - bounds.height()) / 2 - bounds.y()

        painter.translate(x, y)
        painter.strokePath(path, pen)
        painter.fillPath(path, self._color)


class EEGDataBuffer:
    """スレッドセーフなデータバッファ"""

    def __init__(self, max_points=MAX_EEG_POINTS):
        self.eeg = {
            "TP9": deque(maxlen=max_points),
            "AF7": deque(maxlen=max_points),
            "AF8": deque(maxlen=max_points),
            "TP10": deque(maxlen=max_points),
        }
        # 周波数帯域も時系列で保持（100サンプル = 約10秒）
        band_max = 100
        self.theta = deque(maxlen=band_max)
        self.alpha = deque(maxlen=band_max)
        self.beta = deque(maxlen=band_max)
        self.lock = threading.Lock()

    def update_eeg(self, tp9, af7, af8, tp10):
        with self.lock:
            self.eeg["TP9"].append(tp9)
            self.eeg["AF7"].append(af7)
            self.eeg["AF8"].append(af8)
            self.eeg["TP10"].append(tp10)

    def update_theta(self, value):
        with self.lock:
            self.theta.append(value)

    def update_alpha(self, value):
        with self.lock:
            self.alpha.append(value)

    def update_beta(self, value):
        with self.lock:
            self.beta.append(value)

    def get_eeg_data(self):
        with self.lock:
            return {k: np.array(v) for k, v in self.eeg.items()}

    def get_band_power(self):
        with self.lock:
            return (
                np.array(self.theta),
                np.array(self.alpha),
                np.array(self.beta),
            )


class OBSOverlayWindow(QtWidgets.QMainWindow):
    """OBS用オーバーレイウィンドウ"""

    def __init__(self, data_buffer: EEGDataBuffer):
        super().__init__()
        self.data = data_buffer
        self.setup_ui()
        self.setup_timer()

    def setup_ui(self):
        # ウィンドウ設定
        self.setWindowTitle("EEG Overlay for OBS")
        self.setFixedSize(WINDOW_WIDTH, WINDOW_HEIGHT)

        # 中央ウィジェット
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        central.setStyleSheet(f"background-color: {CHROMA_KEY_COLOR};")

        # メインレイアウト（左右分割）
        main_layout = QtWidgets.QHBoxLayout(central)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(10)

        # === 左: バンドパワー時系列グラフ ===
        self.band_plot = pg.PlotWidget()
        self.band_plot.setBackground(CHROMA_KEY_COLOR)

        # 軸・グリッド全て非表示（線だけ）
        self.band_plot.setYRange(0, 1.5)
        self.band_plot.setXRange(0, 100)
        self.band_plot.hideAxis("left")
        self.band_plot.hideAxis("bottom")

        # 各帯域のライン（太く）
        self.theta_line = self.band_plot.plot(
            [], [], pen=pg.mkPen(color=BAND_COLORS["theta"], width=6)
        )
        self.alpha_line = self.band_plot.plot(
            [], [], pen=pg.mkPen(color=BAND_COLORS["alpha"], width=6)
        )
        self.beta_line = self.band_plot.plot(
            [], [], pen=pg.mkPen(color=BAND_COLORS["beta"], width=6)
        )

        main_layout.addWidget(self.band_plot, stretch=3)

        # === 右: ラベルパネル ===
        label_panel = QtWidgets.QWidget()
        label_panel.setStyleSheet(f"background-color: {CHROMA_KEY_COLOR};")
        label_layout = QtWidgets.QVBoxLayout(label_panel)
        label_layout.setContentsMargins(10, 10, 10, 10)
        label_layout.setSpacing(5)

        # 各指標のラベルを作成
        self.theta_label = self._create_label("Theta", BAND_COLORS["theta"])
        self.alpha_label = self._create_label("Alpha", BAND_COLORS["alpha"])
        self.beta_label = self._create_label("Beta", BAND_COLORS["beta"])

        label_layout.addStretch()
        label_layout.addWidget(self.theta_label)
        label_layout.addStretch()
        label_layout.addWidget(self.alpha_label)
        label_layout.addStretch()
        label_layout.addWidget(self.beta_label)
        label_layout.addStretch()

        main_layout.addWidget(label_panel, stretch=1)

    def _create_label(self, name: str, color: str) -> OutlinedLabel:
        """指標用ラベル（縁取り付き）を作成"""
        label = OutlinedLabel(f"{name}\n---", color)
        return label

    def setup_timer(self):
        """更新タイマー設定"""
        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.update_display)
        self.timer.start(UPDATE_INTERVAL_MS)

    def update_display(self):
        """グラフとラベルを更新"""
        # バンドパワー時系列更新
        theta, alpha, beta = self.data.get_band_power()

        if len(theta) > 0:
            self.theta_line.setData(range(len(theta)), theta)
            self.theta_label.setText(f"Theta\n{theta[-1]:.2f}")
        if len(alpha) > 0:
            self.alpha_line.setData(range(len(alpha)), alpha)
            self.alpha_label.setText(f"Alpha\n{alpha[-1]:.2f}")
        if len(beta) > 0:
            self.beta_line.setData(range(len(beta)), beta)
            self.beta_label.setText(f"Beta\n{beta[-1]:.2f}")


def create_osc_handlers(data_buffer: EEGDataBuffer):
    """OSCハンドラーを作成"""

    def eeg_handler(address, *args):
        if len(args) >= 4:
            data_buffer.update_eeg(args[0], args[1], args[2], args[3])

    def theta_handler(address, *args):
        avg = sum(args) / len(args) if args else 0
        print(f"[Theta] args={args}, avg={avg:.3f}, avg*10={avg*10:.1f}")
        data_buffer.update_theta(avg)

    def alpha_handler(address, *args):
        avg = sum(args) / len(args) if args else 0
        print(f"[Alpha] args={args}, avg={avg:.3f}, avg*10={avg*10:.1f}")
        data_buffer.update_alpha(avg)

    def beta_handler(address, *args):
        avg = sum(args) / len(args) if args else 0
        print(f"[Beta] args={args}, avg={avg:.3f}, avg*10={avg*10:.1f}")
        data_buffer.update_beta(avg)

    return eeg_handler, theta_handler, alpha_handler, beta_handler


def start_osc_server(data_buffer: EEGDataBuffer, port: int):
    """OSCサーバーを開始（別スレッドで実行）"""
    eeg_h, theta_h, alpha_h, beta_h = create_osc_handlers(data_buffer)

    disp = dispatcher.Dispatcher()
    disp.map("/muse/eeg", eeg_h)
    disp.map("/muse/elements/theta_absolute", theta_h)
    disp.map("/muse/elements/alpha_absolute", alpha_h)
    disp.map("/muse/elements/beta_absolute", beta_h)

    server = osc_server.ThreadingOSCUDPServer(("0.0.0.0", port), disp)
    print(f"OSC Server listening on port {port}")
    server.serve_forever()


def main():
    import argparse

    parser = argparse.ArgumentParser(description="OBS EEG Overlay")
    parser.add_argument("--port", type=int, default=PORT, help=f"OSC port (default: {PORT})")
    args = parser.parse_args()

    # データバッファ
    data_buffer = EEGDataBuffer()

    # OSCサーバーを別スレッドで開始
    osc_thread = threading.Thread(
        target=start_osc_server, args=(data_buffer, args.port), daemon=True
    )
    osc_thread.start()

    # Qt アプリケーション
    app = QtWidgets.QApplication(sys.argv)
    window = OBSOverlayWindow(data_buffer)

    print("=" * 50)
    print("OBS EEG Overlay（ニューロフィードバック用）")
    print("=" * 50)
    print(f"Window size: {WINDOW_WIDTH}x{WINDOW_HEIGHT}")
    print(f"Background: {CHROMA_KEY_COLOR} (Chroma Key Green)")
    print(f"OSC Port: {args.port}")
    print()
    print("表示指標（目標.md対応）:")
    print("  - Theta（紫）: 注意散漫 → 低いほど良い")
    print("  - Alpha（緑）: 処理モード → バランスが大事")
    print("  - Beta（黄）: 静止集中 → 高いほど良い")
    print()
    print("Mind Monitorの設定:")
    print(f"  - OSC Stream: ON")
    print(f"  - IP Address: <このPCのIP>")
    print(f"  - Port: {args.port}")
    print()
    print("OBSの設定:")
    print("  1. ウィンドウキャプチャでこのウィンドウを選択")
    print("  2. フィルタ「クロマキー」を追加")
    print("  3. キーカラータイプ: 緑")
    print("=" * 50)

    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
