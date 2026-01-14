"""
OSCサーバー - Muse/Mind MonitorからのOSCメッセージ受信

BandRegistryと連携し、動的にハンドラーを生成する。
"""
import threading
from typing import Optional, Callable

from pythonosc import dispatcher, osc_server

from ..domain.band_registry import BandRegistry
from ..application.data_buffer import EEGDataBuffer


class OSCServer:
    """
    OSCサーバー管理

    BandRegistryから動的にディスパッチャを構築し、
    受信したデータをEEGDataBufferに転送する。
    """

    def __init__(
        self,
        port: int,
        host: str,
        band_registry: BandRegistry,
        data_buffer: EEGDataBuffer,
        debug: bool = False
    ):
        """
        Args:
            port: リッスンポート
            host: リッスンホスト
            band_registry: 周波数帯域レジストリ
            data_buffer: データバッファ
            debug: デバッグ出力を有効にするか
        """
        self._port = port
        self._host = host
        self._registry = band_registry
        self._buffer = data_buffer
        self._debug = debug
        self._server: Optional[osc_server.ThreadingOSCUDPServer] = None
        self._thread: Optional[threading.Thread] = None

    def _create_dispatcher(self) -> dispatcher.Dispatcher:
        """
        レジストリから動的にディスパッチャを構築

        Returns:
            dispatcher.Dispatcher: 構築されたディスパッチャ
        """
        disp = dispatcher.Dispatcher()

        # EEGハンドラー（固定）
        def eeg_handler(address, *args):
            if len(args) >= 4:
                self._buffer.update_eeg(args[0], args[1], args[2], args[3])

        disp.map("/muse/eeg", eeg_handler)

        # 帯域ハンドラー（動的生成）
        for band in self._registry.get_all():
            # クロージャで帯域名をキャプチャ
            handler = self._make_band_handler(band.name)
            disp.map(band.osc_path, handler)

        # === センサーハンドラー（動的生成） ===
        sensor_config = self._buffer.sensor_config

        # 加速度センサー
        if sensor_config.motion_enabled and sensor_config.accelerometer_enabled:
            disp.map("/muse/acc", self._accelerometer_handler)

        # ジャイロスコープ
        if sensor_config.motion_enabled and sensor_config.gyroscope_enabled:
            disp.map("/muse/gyro", self._gyroscope_handler)

        # 信号品質
        if sensor_config.device_status_enabled and sensor_config.signal_quality_enabled:
            disp.map("/muse/elements/is_good", self._signal_quality_handler)

        # バッテリー
        if sensor_config.device_status_enabled and sensor_config.battery_enabled:
            disp.map("/muse/batt", self._battery_handler)

        # 接触検知
        if sensor_config.device_status_enabled and sensor_config.touching_forehead_enabled:
            disp.map("/muse/elements/touching_forehead", self._touching_forehead_handler)

        # 瞬目検知
        if sensor_config.events_enabled and sensor_config.blink_enabled:
            disp.map("/muse/elements/blink", self._blink_handler)

        # 顎クレンチ検知
        if sensor_config.events_enabled and sensor_config.jaw_clench_enabled:
            disp.map("/muse/elements/jaw_clench", self._jaw_clench_handler)

        return disp

    def _make_band_handler(self, band_name: str) -> Callable:
        """
        帯域用のOSCハンドラーを生成

        Args:
            band_name: 帯域名

        Returns:
            Callable: OSCハンドラー関数
        """
        def handler(address, *args):
            # 複数の値が来た場合は平均を取る
            avg = sum(args) / len(args) if args else 0

            if self._debug:
                print(f"[{band_name.upper()}] args={args}, avg={avg:.3f}")

            self._buffer.update_band(band_name, avg)

        return handler

    # === センサーハンドラー ===

    def _accelerometer_handler(self, address, *args):
        """加速度センサー: [x, y, z]"""
        if len(args) >= 3:
            if self._debug:
                print(f"[ACC] x={args[0]:.3f}, y={args[1]:.3f}, z={args[2]:.3f}")
            self._buffer.update_accelerometer(args[0], args[1], args[2])

    def _gyroscope_handler(self, address, *args):
        """ジャイロスコープ: [x, y, z]"""
        if len(args) >= 3:
            if self._debug:
                print(f"[GYRO] x={args[0]:.3f}, y={args[1]:.3f}, z={args[2]:.3f}")
            self._buffer.update_gyroscope(args[0], args[1], args[2])

    def _signal_quality_handler(self, address, *args):
        """信号品質: [TP9, AF7, AF8, TP10]"""
        if len(args) >= 4:
            if self._debug:
                print(f"[SIGNAL] TP9={args[0]}, AF7={args[1]}, AF8={args[2]}, TP10={args[3]}")
            self._buffer.update_signal_quality(
                int(args[0]), int(args[1]), int(args[2]), int(args[3])
            )

    def _battery_handler(self, address, *args):
        """バッテリー: [charge%, fuel_gauge, adc, temp]"""
        if len(args) >= 4:
            if self._debug:
                print(f"[BATT] charge={args[0]:.1f}%, temp={args[3]:.1f}C")
            self._buffer.update_battery(args[0], args[1], args[2], args[3])

    def _touching_forehead_handler(self, address, *args):
        """接触検知: [0/1]"""
        if args:
            touching = bool(args[0])
            if self._debug:
                print(f"[TOUCH] forehead={touching}")
            self._buffer.update_touching_forehead(touching)

    def _blink_handler(self, address, *args):
        """瞬目検知: [0/1]"""
        if args:
            detected = bool(args[0])
            if self._debug and detected:
                print("[EVENT] Blink detected!")
            self._buffer.update_blink(detected)

    def _jaw_clench_handler(self, address, *args):
        """顎クレンチ検知: [0/1]"""
        if args:
            detected = bool(args[0])
            if self._debug and detected:
                print("[EVENT] Jaw clench detected!")
            self._buffer.update_jaw_clench(detected)

    def start(self) -> threading.Thread:
        """
        サーバーを別スレッドで開始

        Returns:
            threading.Thread: サーバースレッド
        """
        disp = self._create_dispatcher()

        self._server = osc_server.ThreadingOSCUDPServer(
            (self._host, self._port), disp
        )

        self._thread = threading.Thread(
            target=self._server.serve_forever,
            daemon=True
        )
        self._thread.start()

        print(f"OSC Server listening on {self._host}:{self._port}")

        # 登録されている帯域を表示
        print(f"Registered bands: {', '.join(self._registry.get_names())}")

        return self._thread

    def stop(self) -> None:
        """サーバーを停止"""
        if self._server:
            self._server.shutdown()
            self._server = None

        if self._thread:
            self._thread.join(timeout=1.0)
            self._thread = None

    @property
    def is_running(self) -> bool:
        """サーバーが稼働中かどうか"""
        return self._thread is not None and self._thread.is_alive()

    @property
    def port(self) -> int:
        """リッスンポート"""
        return self._port

    @property
    def host(self) -> str:
        """リッスンホスト"""
        return self._host
