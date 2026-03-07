"""
通信クラス: OSC受信、WebSocketサーバー、ブリッジ
"""
import threading
import csv
import asyncio
import json
import time
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any, Set

from aiohttp import web
from pythonosc import dispatcher, osc_server
from PyQt5.QtCore import pyqtSignal, QObject, QTimer

from .core import SignalEmitter, MovingAverageCalculator
from .constants import OSC_DATA_TYPES, get_local_ip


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
        # オーバーレイフォルダのパス（パッケージの親ディレクトリ/overlays）
        self._overlays_dir = Path(__file__).parent.parent / "overlays"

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
        <h1>OpenMuse オーバーレイ</h1>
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

    def __init__(self, signal_emitter: SignalEmitter, port: int = 8765):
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
