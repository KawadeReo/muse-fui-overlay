"""
Mind Monitor OSC Receiver
OSCデータの受信とGUIによるON/OFF切り替え + EEGビジュアライゼーション
"""
import sys
import threading
import csv
import socket
import asyncio
import json
import webbrowser
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any, List, Set
from collections import deque

import math
import time

import numpy as np
from aiohttp import web
import pyqtgraph as pg
import pyqtgraph.opengl as gl
from pythonosc import dispatcher, osc_server
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGroupBox, QCheckBox, QPushButton, QLineEdit, QLabel, QGridLayout,
    QListWidget, QSlider, QComboBox, QProgressBar
)
from PyQt5.QtCore import Qt, pyqtSignal, QObject, QTimer
from PyQt5.QtGui import QPainter, QPen, QColor, QRadialGradient

# PyQtGraph設定
pg.setConfigOptions(antialias=False)
pg.setConfigOption('background', 'k')
pg.setConfigOption('foreground', 'w')


def get_local_ip() -> str:
    """ローカルIPアドレスを取得"""
    try:
        # ダミー接続でローカルIPを取得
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


class MovingAverageCalculator:
    """移動平均計算クラス（OBSオーバーレイ用）"""

    BAND_NAMES = ['delta', 'theta', 'alpha', 'beta', 'gamma']

    def __init__(self, window_seconds: float = 1.0, sample_rate: float = 10.0):
        """
        Args:
            window_seconds: 移動平均のウィンドウ幅（秒）
            sample_rate: サンプリングレート（Hz）、Muse OSCは約10Hz
        """
        self._window_seconds = window_seconds
        self._sample_rate = sample_rate
        self._max_samples = int(window_seconds * sample_rate)
        self._buffers: Dict[str, deque] = {
            band: deque(maxlen=self._max_samples)
            for band in self.BAND_NAMES
        }
        # 後頭部チャンネル（TP9/TP10）専用バッファ
        self._posterior_buffers: Dict[str, deque] = {
            band: deque(maxlen=self._max_samples)
            for band in self.BAND_NAMES
        }
        self._exclude_delta = False
        # ノイズクレンジング用
        self._noise_cleansing_enabled = False
        self._delta_threshold = 1.0  # Delta閾値（絶対パワー実数値）
        self._last_valid_relative: Dict[str, float] = {band: 0.0 for band in self.BAND_NAMES}
        self._last_valid_posterior_relative: Dict[str, float] = {band: 0.0 for band in self.BAND_NAMES}
        self._is_noise = False
        self._is_posterior_noise = False
        # ベースライン測定用
        self._baseline_ratio: Optional[float] = None
        self._is_measuring_baseline = False
        self._baseline_samples: List[float] = []
        self._baseline_duration_seconds = 30.0
        self._baseline_start_time: Optional[float] = None

    def set_window_seconds(self, seconds: float):
        """移動平均のウィンドウ幅を変更"""
        self._window_seconds = seconds
        self._max_samples = int(seconds * self._sample_rate)
        for band in self.BAND_NAMES:
            # 全チャンネルバッファ
            old_data = list(self._buffers[band])
            self._buffers[band] = deque(old_data[-self._max_samples:], maxlen=self._max_samples)
            # 後頭部チャンネルバッファ
            old_posterior = list(self._posterior_buffers[band])
            self._posterior_buffers[band] = deque(old_posterior[-self._max_samples:], maxlen=self._max_samples)

    def set_exclude_delta(self, exclude: bool):
        """Delta波の除外設定を変更"""
        self._exclude_delta = exclude

    def set_noise_cleansing_enabled(self, enabled: bool):
        """ノイズクレンジングの有効/無効を設定"""
        self._noise_cleansing_enabled = enabled
        if not enabled:
            self._is_noise = False

    def set_delta_threshold(self, threshold: float):
        """Delta閾値を設定（絶対パワー実数値）"""
        self._delta_threshold = max(0.1, threshold)

    def is_noise_detected(self) -> bool:
        """現在のサンプルがノイズかどうか"""
        return self._is_noise

    def add_sample(self, band_name: str, values: List[float]):
        """4チャンネルの平均値をバッファに追加

        チャンネル順序: [TP9, AF7, AF8, TP10]
        - TP9/TP10: 後頭部（耳の後ろ）- Delta計測に信頼性高
        - AF7/AF8: 前頭部（額）- Deltaはアーティファクトの影響を受けやすい
        """
        if band_name in self._buffers and values:
            # 全チャンネル平均
            avg = sum(values) / len(values)
            self._buffers[band_name].append(avg)

            # 後頭部チャンネル（TP9/TP10）のみの平均
            if len(values) >= 4:
                posterior_avg = (values[0] + values[3]) / 2  # TP9 + TP10
                self._posterior_buffers[band_name].append(posterior_avg)

    def get_averages(self) -> Dict[str, float]:
        """全帯域の移動平均を取得"""
        result = {}
        for band in self.BAND_NAMES:
            if self._buffers[band]:
                result[band] = sum(self._buffers[band]) / len(self._buffers[band])
            else:
                result[band] = 0.0
        return result

    def get_relative(self) -> Dict[str, float]:
        """相対パワー（%）を計算"""
        avgs = self.get_averages()
        if self._exclude_delta:
            total = sum(v for k, v in avgs.items() if k != 'delta')
        else:
            total = sum(avgs.values())
        if total == 0:
            return {band: 0.0 for band in self.BAND_NAMES}
        result = {}
        for band, val in avgs.items():
            if self._exclude_delta and band == 'delta':
                result[band] = 0.0
            else:
                result[band] = (val / total) * 100

        # ノイズクレンジング: Delta絶対パワー閾値チェック
        if self._noise_cleansing_enabled:
            delta_absolute = avgs.get('delta', 0.0)
            if delta_absolute > self._delta_threshold:
                # ノイズ検出: 前回の有効な値を返す
                self._is_noise = True
                return self._last_valid_relative.copy()
            else:
                # 有効なデータ: 現在値を保存
                self._is_noise = False
                self._last_valid_relative = result.copy()
        else:
            self._is_noise = False

        return result

    def get_posterior_averages(self) -> Dict[str, float]:
        """後頭部チャンネル（TP9/TP10）のみの移動平均を取得"""
        result = {}
        for band in self.BAND_NAMES:
            if self._posterior_buffers[band]:
                result[band] = sum(self._posterior_buffers[band]) / len(self._posterior_buffers[band])
            else:
                result[band] = 0.0
        return result

    def get_posterior_relative(self) -> Dict[str, float]:
        """後頭部チャンネル（TP9/TP10）のみの相対パワー（%）を計算

        Museデバイスでは前頭部チャンネル（AF7/AF8）のDelta計測は
        アーティファクトの影響を受けやすいため、後頭部チャンネルのみを
        使用することでより正確なDelta値が得られる。
        """
        avgs = self.get_posterior_averages()

        if self._exclude_delta:
            total = sum(v for k, v in avgs.items() if k != 'delta')
        else:
            total = sum(avgs.values())
        if total == 0:
            return {band: 0.0 for band in self.BAND_NAMES}
        result = {}
        for band, val in avgs.items():
            if self._exclude_delta and band == 'delta':
                result[band] = 0.0
            else:
                result[band] = (val / total) * 100

        # ノイズクレンジング: Delta絶対パワー閾値チェック（後頭部チャンネル用）
        if self._noise_cleansing_enabled:
            delta_absolute = avgs.get('delta', 0.0)
            if delta_absolute > self._delta_threshold:
                self._is_posterior_noise = True
                return self._last_valid_posterior_relative.copy()
            else:
                self._is_posterior_noise = False
                self._last_valid_posterior_relative = result.copy()
        else:
            self._is_posterior_noise = False

        return result

    # ベースライン測定関連メソッド
    def start_baseline_measurement(self, duration_seconds: float = 30.0):
        """ベースライン測定を開始"""
        self._is_measuring_baseline = True
        self._baseline_samples = []
        self._baseline_duration_seconds = duration_seconds
        self._baseline_start_time = time.time()

    def stop_baseline_measurement(self) -> Optional[float]:
        """ベースライン測定を停止し、結果を返す"""
        self._is_measuring_baseline = False
        if not self._baseline_samples:
            return None
        self._baseline_ratio = self._calculate_robust_mean(self._baseline_samples)
        return self._baseline_ratio

    def get_baseline_progress(self) -> float:
        """測定進捗を0-100%で返す"""
        if not self._is_measuring_baseline or self._baseline_start_time is None:
            return 0.0
        elapsed = time.time() - self._baseline_start_time
        return min(100.0, (elapsed / self._baseline_duration_seconds) * 100)

    def is_measuring_baseline(self) -> bool:
        """測定中かどうか"""
        return self._is_measuring_baseline

    def get_baseline_ratio(self) -> Optional[float]:
        """ベースライン比率を取得"""
        return self._baseline_ratio

    def set_baseline_ratio(self, ratio: float):
        """ベースラインを手動設定"""
        self._baseline_ratio = ratio

    def clear_baseline(self):
        """ベースラインをクリア"""
        self._baseline_ratio = None

    def _calculate_robust_mean(self, samples: List[float]) -> float:
        """外れ値を除去した平均を計算（IQR法）"""
        if not samples:
            return 0.0
        sorted_samples = sorted(samples)
        n = len(sorted_samples)
        q1_idx = n // 4
        q3_idx = 3 * n // 4
        q1 = sorted_samples[q1_idx]
        q3 = sorted_samples[q3_idx]
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        filtered = [s for s in samples if lower <= s <= upper]
        return sum(filtered) / len(filtered) if filtered else sum(samples) / len(samples)

    def collect_baseline_sample(self, relative: Dict[str, float]):
        """ベースラインサンプルを収集"""
        if not self._is_measuring_baseline:
            return

        beta = relative.get('beta', 0.0)
        alpha = relative.get('alpha', 0.0)
        theta = relative.get('theta', 0.0)
        denominator = alpha + theta
        if denominator > 0:
            ratio = beta / denominator
            self._baseline_samples.append(ratio)

        # 測定完了チェック
        if self._baseline_start_time:
            elapsed = time.time() - self._baseline_start_time
            if elapsed >= self._baseline_duration_seconds:
                self.stop_baseline_measurement()


class WebSocketServer:
    """非同期WebSocket + HTTPサーバー（OBSオーバーレイ用）"""

    def __init__(self, host: str = '0.0.0.0', port: int = 8765):
        self._host = host
        self._port = port
        self._clients: Set[web.WebSocketResponse] = set()
        self._app: Optional[web.Application] = None
        self._runner: Optional[web.AppRunner] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._error: Optional[str] = None  # エラーメッセージを保持
        # オーバーレイフォルダのパス
        self._overlays_dir = Path(__file__).parent / "overlays"

    async def _websocket_handler(self, request: web.Request) -> web.WebSocketResponse:
        """WebSocket接続ハンドラー"""
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        self._clients.add(ws)
        print(f"[WebSocket] クライアント接続 (現在: {len(self._clients)})")

        try:
            async for msg in ws:
                pass  # クライアントからのメッセージは無視
        finally:
            self._clients.discard(ws)
            print(f"[WebSocket] クライアント切断 (現在: {len(self._clients)})")

        return ws

    async def _index_handler(self, request: web.Request) -> web.Response:
        """インデックスページハンドラー（オーバーレイ一覧）"""
        # オーバーレイフォルダ内のHTMLファイルを検索
        html_files = []
        if self._overlays_dir.exists():
            html_files = sorted(self._overlays_dir.glob("*.html"))

        # オーバーレイ情報
        overlay_info = {
            "focus_gauge.html": ("集中度ゲージ", "Beta/(Alpha+Theta)比で集中度を表示"),
            "focus_gauge_fui.html?solid=1": ("集中度ゲージ (SF風)", "Sci-Fi UIデザインの集中度ゲージ"),
            "stacked_area_chart.html": ("脳波チャート", "5帯域の相対パワーをエリアチャートで表示"),
            "stacked_area_chart_fui.html": ("脳波チャート (SF風)", "Sci-Fi UIデザインの脳波チャート"),
            "led_indicators.html": ("イベントインジケーター", "瞬目と顎クレンチをLED風に表示"),
        }

        # HTMLを生成
        links_html = ""
        for f in html_files:
            name = f.name
            info = overlay_info.get(name, (name, ""))
            title, desc = info
            links_html += f'''
            <a href="/{name}" class="overlay-link">
                <div class="overlay-title">{title}</div>
                <div class="overlay-file">{name}</div>
                <div class="overlay-desc">{desc}</div>
            </a>
            '''

        html = f'''<!DOCTYPE html>
<html lang="ja">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>OpenMuse オーバーレイ</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            min-height: 100vh;
            color: #fff;
            padding: 40px 20px;
        }}
        .container {{
            max-width: 800px;
            margin: 0 auto;
        }}
        h1 {{
            text-align: center;
            margin-bottom: 10px;
            font-size: 2rem;
            background: linear-gradient(90deg, #4ECDC4, #45B7D1);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }}
        .subtitle {{
            text-align: center;
            color: #888;
            margin-bottom: 40px;
        }}
        .ws-info {{
            background: rgba(78, 205, 196, 0.1);
            border: 1px solid rgba(78, 205, 196, 0.3);
            border-radius: 8px;
            padding: 15px 20px;
            margin-bottom: 30px;
            text-align: center;
        }}
        .ws-info code {{
            background: rgba(0,0,0,0.3);
            padding: 4px 8px;
            border-radius: 4px;
            font-family: monospace;
            color: #4ECDC4;
        }}
        .overlay-grid {{
            display: grid;
            gap: 15px;
        }}
        .overlay-link {{
            display: block;
            background: rgba(255,255,255,0.05);
            border: 1px solid rgba(255,255,255,0.1);
            border-radius: 12px;
            padding: 20px;
            text-decoration: none;
            color: inherit;
            transition: all 0.3s ease;
        }}
        .overlay-link:hover {{
            background: rgba(255,255,255,0.1);
            border-color: #4ECDC4;
            transform: translateY(-2px);
        }}
        .overlay-title {{
            font-size: 1.2rem;
            font-weight: 600;
            margin-bottom: 5px;
            color: #fff;
        }}
        .overlay-file {{
            font-family: monospace;
            font-size: 0.85rem;
            color: #4ECDC4;
            margin-bottom: 8px;
        }}
        .overlay-desc {{
            font-size: 0.9rem;
            color: #888;
        }}
        .footer {{
            text-align: center;
            margin-top: 40px;
            color: #555;
            font-size: 0.85rem;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>🧠 OpenMuse オーバーレイ</h1>
        <p class="subtitle">OBSブラウザソースで使用できるオーバーレイ一覧</p>

        <div class="ws-info">
            WebSocket接続先: <code>ws://localhost:{self._port}/ws</code>
        </div>

        <div class="overlay-grid">
            {links_html if links_html else '<p style="text-align:center;color:#888;">オーバーレイが見つかりません</p>'}
        </div>

        <div class="footer">
            OpenMuse - Mind Monitor OSC Receiver
        </div>
    </div>
</body>
</html>'''
        return web.Response(text=html, content_type='text/html')

    async def _static_handler(self, request: web.Request) -> web.Response:
        """静的ファイルハンドラー（オーバーレイHTML配信）"""
        filename = request.match_info.get('filename', '')
        file_path = self._overlays_dir / filename

        # セキュリティ: パストラバーサル対策
        try:
            file_path = file_path.resolve()
            if not str(file_path).startswith(str(self._overlays_dir.resolve())):
                return web.Response(status=403, text="Forbidden")
        except Exception:
            return web.Response(status=400, text="Bad Request")

        if not file_path.exists() or not file_path.is_file():
            return web.Response(status=404, text="Not Found")

        # Content-Type判定
        suffix = file_path.suffix.lower()
        content_types = {
            '.html': 'text/html',
            '.css': 'text/css',
            '.js': 'application/javascript',
            '.json': 'application/json',
            '.png': 'image/png',
            '.jpg': 'image/jpeg',
            '.jpeg': 'image/jpeg',
            '.gif': 'image/gif',
            '.svg': 'image/svg+xml',
        }
        content_type = content_types.get(suffix, 'application/octet-stream')

        # ファイル読み込み
        try:
            if suffix in ['.html', '.css', '.js', '.json', '.svg']:
                content = file_path.read_text(encoding='utf-8')
                return web.Response(text=content, content_type=content_type)
            else:
                content = file_path.read_bytes()
                return web.Response(body=content, content_type=content_type)
        except Exception as e:
            return web.Response(status=500, text=f"Internal Server Error: {e}")

    async def broadcast(self, data: dict):
        """全クライアントにJSONを送信"""
        if not self._clients:
            return
        message = json.dumps(data)
        dead_clients = set()
        for ws in self._clients:
            try:
                await ws.send_str(message)
            except Exception:
                dead_clients.add(ws)
        self._clients -= dead_clients

    def broadcast_sync(self, data: dict):
        """同期的にブロードキャスト（別スレッドから呼び出し用）"""
        if self._loop and self._clients:
            asyncio.run_coroutine_threadsafe(self.broadcast(data), self._loop)

    async def _start_server(self):
        """サーバーを開始"""
        self._app = web.Application()
        # WebSocketエンドポイント
        self._app.router.add_get('/ws', self._websocket_handler)
        # HTTPエンドポイント（インデックスページ）
        self._app.router.add_get('/', self._index_handler)
        # 静的ファイル配信（オーバーレイHTML）
        self._app.router.add_get('/{filename}', self._static_handler)
        self._runner = web.AppRunner(self._app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, self._host, self._port)
        await site.start()
        print(f"[Server] HTTP + WebSocket サーバー開始:")
        print(f"         http://localhost:{self._port}/     (オーバーレイ一覧)")
        print(f"         ws://localhost:{self._port}/ws    (WebSocket)")

    def _run_server(self):
        """別スレッドでサーバーを実行"""
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._start_server())
            self._loop.run_forever()
        except OSError as e:
            self._error = f"ポート {self._port} は既に使用されています"
            print(f"[WebSocket] エラー: {self._error}")

    def start(self):
        """サーバーを開始（別スレッド）"""
        if self._thread and self._thread.is_alive():
            return
        self._error = None  # エラーをリセット
        self._thread = threading.Thread(target=self._run_server, daemon=True)
        self._thread.start()
        # スレッド起動を少し待ってエラーを確認
        self._thread.join(timeout=0.5)

    @property
    def error(self) -> Optional[str]:
        """起動エラーメッセージを取得"""
        return self._error

    def stop(self):
        """サーバーを停止"""
        if self._loop:
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread:
            self._thread.join(timeout=2.0)
            self._thread = None
        print("[WebSocket] サーバー停止")

    @property
    def client_count(self) -> int:
        """接続中のクライアント数"""
        return len(self._clients)


class WebSocketBridge(QObject):
    """SignalEmitterとWebSocketサーバーの橋渡し"""

    # ベースライン測定シグナル
    baseline_progress_updated = pyqtSignal(float)  # 進捗0-100
    baseline_completed = pyqtSignal(float)  # ベースライン値

    def __init__(self, signal_emitter: 'SignalEmitter', port: int = 8765):
        super().__init__()
        self._signal_emitter = signal_emitter
        self._server = WebSocketServer(port=port)
        self._calculator = MovingAverageCalculator()
        self._is_running = False
        self._baseline_timer: Optional[QTimer] = None
        self._solid_rings = False  # ソリッドモード（リング不透明化）

    def set_solid_rings(self, enabled: bool):
        """ソリッドモード（リング不透明化）を設定"""
        self._solid_rings = enabled
        self._broadcast_settings()

    def _broadcast_settings(self):
        """設定をWebSocket経由で送信"""
        data = {
            "type": "settings",
            "timestamp": int(time.time() * 1000),
            "solidRings": self._solid_rings
        }
        self._server.broadcast_sync(data)

    def set_moving_average_seconds(self, seconds: float):
        """移動平均の秒数を設定"""
        self._calculator.set_window_seconds(seconds)

    def set_exclude_delta(self, exclude: bool):
        """Delta波の除外設定を変更"""
        self._calculator.set_exclude_delta(exclude)

    def set_noise_cleansing_enabled(self, enabled: bool):
        """ノイズクレンジングの有効/無効を設定"""
        self._calculator.set_noise_cleansing_enabled(enabled)

    def set_delta_threshold(self, threshold: float):
        """Delta閾値を設定（相対パワー%）"""
        self._calculator.set_delta_threshold(threshold)

    def start(self):
        """ブリッジを開始"""
        if self._is_running:
            return
        self._server.start()
        self._signal_emitter.band_power_received.connect(self._on_band_power)
        self._signal_emitter.blink_received.connect(self._on_blink)
        self._signal_emitter.jaw_clench_received.connect(self._on_jaw_clench)
        self._is_running = True

    def stop(self):
        """ブリッジを停止"""
        if not self._is_running:
            return
        try:
            self._signal_emitter.band_power_received.disconnect(self._on_band_power)
            self._signal_emitter.blink_received.disconnect(self._on_blink)
            self._signal_emitter.jaw_clench_received.disconnect(self._on_jaw_clench)
        except TypeError:
            pass
        self._server.stop()
        self._is_running = False

    def _on_band_power(self, band_name: str, values):
        """帯域パワー受信時"""
        self._calculator.add_sample(band_name, list(values))
        relative = self._calculator.get_relative()
        posterior_relative = self._calculator.get_posterior_relative()

        # ベースライン測定中ならサンプルを収集
        self._calculator.collect_baseline_sample(relative)

        data = {
            "type": "band_power",
            "timestamp": int(time.time() * 1000),
            "relative": relative,
            "posteriorRelative": posterior_relative,  # 後頭部チャンネル（TP9/TP10）のみ
            "excludeDelta": self._calculator._exclude_delta,
            "noiseDetected": self._calculator.is_noise_detected(),
            # ベースライン情報
            "baseline": self._calculator.get_baseline_ratio(),
            "isMeasuringBaseline": self._calculator.is_measuring_baseline(),
            "baselineProgress": self._calculator.get_baseline_progress(),
            # 表示設定
            "solidRings": self._solid_rings
        }
        self._server.broadcast_sync(data)

    def _on_blink(self, detected: bool):
        """瞬き検知時"""
        if detected:
            data = {
                "type": "event",
                "timestamp": int(time.time() * 1000),
                "event": "blink"
            }
            self._server.broadcast_sync(data)

    def _on_jaw_clench(self, detected: bool):
        """顎クレンチ検知時"""
        if detected:
            data = {
                "type": "event",
                "timestamp": int(time.time() * 1000),
                "event": "jaw_clench"
            }
            self._server.broadcast_sync(data)

    # ベースライン測定メソッド
    def start_baseline_measurement(self, duration_seconds: float = 30.0):
        """ベースライン測定を開始"""
        # 既存タイマーを停止
        if self._baseline_timer and self._baseline_timer.isActive():
            self._baseline_timer.stop()

        self._calculator.start_baseline_measurement(duration_seconds)
        # 進捗更新用タイマー
        self._baseline_timer = QTimer()
        self._baseline_timer.timeout.connect(self._update_baseline_progress)
        self._baseline_timer.start(100)  # 100ms間隔

    def stop_baseline_measurement(self):
        """ベースライン測定を停止"""
        result = self._calculator.stop_baseline_measurement()
        if self._baseline_timer:
            self._baseline_timer.stop()
            self._baseline_timer = None
        if result is not None:
            self.baseline_completed.emit(result)
            self._broadcast_baseline_info()

    def _update_baseline_progress(self):
        """進捗を更新"""
        progress = self._calculator.get_baseline_progress()
        self.baseline_progress_updated.emit(progress)

        # 完了チェック
        if not self._calculator.is_measuring_baseline():
            if self._baseline_timer:
                self._baseline_timer.stop()
                self._baseline_timer = None
            baseline = self._calculator.get_baseline_ratio()
            if baseline is not None:
                self.baseline_completed.emit(baseline)
                self._broadcast_baseline_info()

    def _broadcast_baseline_info(self):
        """ベースライン情報をWebSocket経由で送信"""
        baseline = self._calculator.get_baseline_ratio()
        data = {
            "type": "baseline_info",
            "timestamp": int(time.time() * 1000),
            "baseline": baseline,
            "isMeasuring": self._calculator.is_measuring_baseline()
        }
        self._server.broadcast_sync(data)

    def get_baseline_ratio(self) -> Optional[float]:
        """ベースライン比率を取得"""
        return self._calculator.get_baseline_ratio()

    def is_measuring_baseline(self) -> bool:
        """ベースライン測定中かどうか"""
        return self._calculator.is_measuring_baseline()

    def clear_baseline(self):
        """ベースラインをクリア"""
        self._calculator.clear_baseline()
        self._broadcast_baseline_info()

    @property
    def client_count(self) -> int:
        """接続中のクライアント数"""
        return self._server.client_count

    @property
    def is_running(self) -> bool:
        return self._is_running

    @property
    def error(self) -> Optional[str]:
        """起動エラーメッセージを取得"""
        return self._server.error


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




# OSCデータタイプの定義
OSC_DATA_TYPES = {
    "eeg": {
        "name": "EEG生データ",
        "path": "/muse/eeg",
        "category": "EEG",
        "default": True
    },
    "delta": {
        "name": "Delta",
        "path": "/muse/elements/delta_absolute",
        "category": "帯域パワー",
        "default": True
    },
    "theta": {
        "name": "Theta",
        "path": "/muse/elements/theta_absolute",
        "category": "帯域パワー",
        "default": True
    },
    "alpha": {
        "name": "Alpha",
        "path": "/muse/elements/alpha_absolute",
        "category": "帯域パワー",
        "default": True
    },
    "beta": {
        "name": "Beta",
        "path": "/muse/elements/beta_absolute",
        "category": "帯域パワー",
        "default": True
    },
    "gamma": {
        "name": "Gamma",
        "path": "/muse/elements/gamma_absolute",
        "category": "帯域パワー",
        "default": True
    },
    "acc": {
        "name": "加速度計",
        "path": "/muse/acc",
        "category": "モーション",
        "default": False
    },
    "gyro": {
        "name": "ジャイロ",
        "path": "/muse/gyro",
        "category": "モーション",
        "default": False
    },
    "blink": {
        "name": "瞬目",
        "path": "/muse/elements/blink",
        "category": "イベント",
        "default": False
    },
    "jaw": {
        "name": "顎クレンチ",
        "path": "/muse/elements/jaw_clench",
        "category": "イベント",
        "default": False
    }
}


class SignalEmitter(QObject):
    """スレッド間通信用のシグナルエミッター"""
    data_received = pyqtSignal(str, str)  # data_type, message
    eeg_raw_received = pyqtSignal(object)  # EEG生データ
    band_power_received = pyqtSignal(str, object)  # 帯域パワー (band_name, raw_values)
    # イベント検知用シグナル
    blink_received = pyqtSignal(bool)  # 瞬目検知
    jaw_clench_received = pyqtSignal(bool)  # 顎クレンチ検知
    # モーションデータ用シグナル
    accelerometer_received = pyqtSignal(object)  # (x, y, z)
    gyroscope_received = pyqtSignal(object)  # (x, y, z)


class OSCReceiver:
    """OSCデータ受信クラス"""

    def __init__(self, signal_emitter: SignalEmitter):
        self._server: Optional[osc_server.ThreadingOSCUDPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._enabled: Dict[str, bool] = {}
        self._log_enabled = False
        self._log_file: Optional[Any] = None
        self._csv_writer: Optional[csv.writer] = None
        self._signal_emitter = signal_emitter

        # デフォルト状態を設定
        for key, config in OSC_DATA_TYPES.items():
            self._enabled[key] = config["default"]

    def set_enabled(self, data_type: str, enabled: bool):
        """データタイプのON/OFFを設定"""
        self._enabled[data_type] = enabled

    def is_enabled(self, data_type: str) -> bool:
        """データタイプが有効かどうか"""
        return self._enabled.get(data_type, False)

    def set_log_enabled(self, enabled: bool):
        """ログ保存のON/OFFを設定"""
        if enabled and not self._log_enabled:
            # ログファイルを開く
            filename = f"osc_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            self._log_file = open(filename, 'w', newline='', encoding='utf-8')
            self._csv_writer = csv.writer(self._log_file)
            self._csv_writer.writerow(['timestamp', 'data_type', 'values'])
            print(f"[LOG] ログファイル作成: {filename}")
        elif not enabled and self._log_enabled:
            # ログファイルを閉じる
            if self._log_file:
                self._log_file.close()
                self._log_file = None
                self._csv_writer = None
                print("[LOG] ログファイルを閉じました")

        self._log_enabled = enabled

    def _log_data(self, data_type: str, values: str):
        """データをログファイルに記録"""
        if self._log_enabled and self._csv_writer:
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]
            self._csv_writer.writerow([timestamp, data_type, values])
            self._log_file.flush()

    def _create_handler(self, data_type: str):
        """OSCハンドラーを生成"""
        def handler(address, *args):
            if not self._enabled.get(data_type, False):
                return

            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]

            # データタイプに応じたフォーマット
            if data_type == "eeg":
                if len(args) >= 4:
                    msg = f"TP9={args[0]:.2f}, AF7={args[1]:.2f}, AF8={args[2]:.2f}, TP10={args[3]:.2f}"
                else:
                    msg = f"values={args}"
            elif data_type in ["acc", "gyro"]:
                if len(args) >= 3:
                    msg = f"x={args[0]:.3f}, y={args[1]:.3f}, z={args[2]:.3f}"
                else:
                    msg = f"values={args}"
            elif data_type in ["blink", "jaw"]:
                msg = f"detected={bool(args[0]) if args else False}"
            else:
                # 帯域パワー（delta, theta, alpha, beta, gamma）
                if len(args) == 1:
                    msg = f"value={args[0]:.4f}"
                elif len(args) >= 4:
                    avg = sum(args) / len(args)
                    msg = f"avg={avg:.4f} (values={[f'{v:.4f}' for v in args]})"
                else:
                    msg = f"values={args}"

            output = f"[{timestamp}] {data_type.upper()}: {msg}"
            print(output)

            # ログに記録
            self._log_data(data_type, msg)

            # GUIに通知
            self._signal_emitter.data_received.emit(data_type, output)

            # ビジュアライゼーション用シグナル（EEG生データのみ）
            if data_type == "eeg" and len(args) >= 4:
                self._signal_emitter.eeg_raw_received.emit(args[:4])

            # 帯域パワーのビジュアライゼーション用シグナル
            # Muse OSC値は log10(PSD) 形式で送信される（単位: log10(μV²/Hz)）
            # 10^x で線形スケール（μV²/Hz）に変換し、相対パワー計算に使用
            if data_type in ["delta", "theta", "alpha", "beta", "gamma"] and len(args) >= 4:
                linear_psd = [10 ** v for v in args[:4]]
                self._signal_emitter.band_power_received.emit(data_type, linear_psd)

            # イベント検知用シグナル
            if data_type == "blink":
                is_blink = bool(args[0]) if args else False
                if is_blink:
                    self._signal_emitter.blink_received.emit(True)

            if data_type == "jaw":
                is_jaw = bool(args[0]) if args else False
                if is_jaw:
                    self._signal_emitter.jaw_clench_received.emit(True)

            # モーションデータ用シグナル
            if data_type == "acc" and len(args) >= 3:
                self._signal_emitter.accelerometer_received.emit(args[:3])

            if data_type == "gyro" and len(args) >= 3:
                self._signal_emitter.gyroscope_received.emit(args[:3])

        return handler

    def start(self, host: str, port: int):
        """OSCサーバーを開始"""
        if self._server:
            print("[ERROR] サーバーは既に起動しています")
            return

        disp = dispatcher.Dispatcher()

        # すべてのデータタイプのハンドラーを登録
        for key, config in OSC_DATA_TYPES.items():
            disp.map(config["path"], self._create_handler(key))

        try:
            self._server = osc_server.ThreadingOSCUDPServer((host, port), disp)
            self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
            self._thread.start()
            local_ip = get_local_ip()
            print(f"[SERVER] OSCサーバー開始: {host}:{port}")
            print(f"[SERVER] Mind MonitorでこのIPを入力: {local_ip}")
            print(f"[SERVER] 有効なデータタイプ: {[k for k, v in self._enabled.items() if v]}")
        except Exception as e:
            print(f"[ERROR] サーバー起動失敗: {e}")
            self._server = None

    def stop(self):
        """OSCサーバーを停止"""
        if self._server:
            self._server.shutdown()
            self._server = None
            print("[SERVER] OSCサーバー停止")

        if self._thread:
            self._thread.join(timeout=1.0)
            self._thread = None

        # ログファイルを閉じる
        if self._log_file:
            self._log_file.close()
            self._log_file = None
            self._csv_writer = None

    @property
    def is_running(self) -> bool:
        """サーバーが稼働中かどうか"""
        return self._server is not None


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


class ComplementaryFilter:
    """加速度計とジャイロスコープの相補フィルター"""

    def __init__(self, alpha: float = 0.98):
        """
        alpha: ジャイロの信頼度（0.0～1.0）
               高い値 = ジャイロ重視（短期的動きに反応）
               低い値 = 加速度計重視（長期的安定性）
        """
        self.alpha = alpha
        self.pitch = 0.0
        self.roll = 0.0
        self.last_time = None

    def update(self, acc_x: float, acc_y: float, acc_z: float,
               gyro_x: float, gyro_y: float, gyro_z: float,
               current_time: float) -> tuple:
        """
        センサーデータを統合して姿勢を更新

        Returns:
            (pitch, roll): 傾き角度（度）
        """
        # 加速度計からの角度
        acc_pitch = math.degrees(math.atan2(acc_x, math.sqrt(acc_y**2 + acc_z**2)))
        acc_roll = math.degrees(math.atan2(acc_y, math.sqrt(acc_x**2 + acc_z**2)))

        if self.last_time is None:
            self.pitch = acc_pitch
            self.roll = acc_roll
        else:
            dt = current_time - self.last_time

            # ジャイロからの角度変化を積分
            gyro_pitch = self.pitch + gyro_x * dt
            gyro_roll = self.roll + gyro_y * dt

            # 相補フィルターで統合
            self.pitch = self.alpha * gyro_pitch + (1 - self.alpha) * acc_pitch
            self.roll = self.alpha * gyro_roll + (1 - self.alpha) * acc_roll

        self.last_time = current_time
        return self.pitch, self.roll

    def reset(self):
        """フィルターをリセット"""
        self.pitch = 0.0
        self.roll = 0.0
        self.last_time = None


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


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
