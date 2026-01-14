"""
EEGログサービス - セッションデータのCSV記録

EEGデータ、Focus Score、閾値状態を定期的にCSVファイルに記録する。
"""
import threading
import time
from datetime import datetime
from typing import Optional, List, TYPE_CHECKING

from ..domain.models import LogConfig
from ..domain.band_registry import BandRegistry
from ..infrastructure.csv_writer import CSVLogWriter

if TYPE_CHECKING:
    from .data_buffer import EEGDataBuffer
    from .feedback_service import FeedbackService
    from .focus_score_service import FocusScoreService


class EEGLoggerService:
    """
    EEGセッションログサービス

    設定された間隔でEEGデータを収集し、CSVファイルに記録する。
    """

    # 基本ヘッダー
    BASE_HEADERS = [
        "timestamp_iso",
        "timestamp_unix",
        "elapsed_seconds",
    ]

    # センサーデータヘッダー
    SENSOR_HEADERS = [
        # 加速度
        "acc_x", "acc_y", "acc_z",
        # ジャイロ
        "gyro_x", "gyro_y", "gyro_z",
        # 信号品質
        "signal_tp9", "signal_af7", "signal_af8", "signal_tp10", "signal_all_good",
        # バッテリー
        "battery_percent", "battery_temp",
        # イベント
        "blink", "jaw_clench", "touching_forehead",
    ]

    def __init__(
        self,
        config: LogConfig,
        band_registry: BandRegistry,
        data_buffer: 'EEGDataBuffer',
        feedback_service: Optional['FeedbackService'] = None,
        focus_score_service: Optional['FocusScoreService'] = None
    ):
        """
        Args:
            config: ログ設定
            band_registry: 周波数帯域レジストリ
            data_buffer: EEGデータバッファ
            feedback_service: フィードバックサービス（オプション）
            focus_score_service: Focus Scoreサービス（オプション）
        """
        self._config = config
        self._registry = band_registry
        self._data_buffer = data_buffer
        self._feedback_service = feedback_service
        self._focus_service = focus_score_service

        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._start_time: Optional[float] = None

        # ヘッダーを動的に構築
        self._headers = self._build_headers()

        # CSVライター
        self._writer = CSVLogWriter(
            output_directory=config.output_directory,
            file_prefix=config.file_prefix,
            headers=self._headers
        )

    def _build_headers(self) -> List[str]:
        """設定に基づいてヘッダーを構築"""
        headers = list(self.BASE_HEADERS)

        # 帯域パワー
        for band in self._registry.get_all():
            headers.append(f"{band.name}_power")

        # Focus Score
        if self._focus_service:
            headers.extend(["focus_score", "focus_trend"])

        # ベースラインと閾値状態
        if self._feedback_service:
            for band in self._registry.get_all():
                headers.append(f"{band.name}_baseline")
            for band in self._registry.get_all():
                headers.append(f"{band.name}_state")
            headers.append("overall_state")

        # センサーデータ
        sensor_config = self._data_buffer.sensor_config
        if sensor_config.motion_enabled or sensor_config.device_status_enabled or sensor_config.events_enabled:
            headers.extend(self.SENSOR_HEADERS)

        headers.append("session_id")
        return headers

    def start(self) -> str:
        """
        ログ記録を開始

        Returns:
            str: セッションID
        """
        with self._lock:
            if self._running:
                return self._writer.session_id or ""

            session_id = self._writer.start_session()
            self._start_time = time.time()
            self._running = True

            # 記録スレッドを開始
            self._thread = threading.Thread(
                target=self._logging_loop,
                daemon=True,
                name="EEGLoggerThread"
            )
            self._thread.start()

            return session_id

    def stop(self) -> None:
        """ログ記録を停止"""
        with self._lock:
            self._running = False

        if self._thread:
            self._thread.join(timeout=2.0)

        self._writer.close()

    def _logging_loop(self) -> None:
        """定期的にログを記録するループ"""
        while self._running:
            try:
                self._write_log_entry()
            except Exception as e:
                print(f"[EEGLogger] Error writing log: {e}")

            time.sleep(self._config.interval_seconds)

    def _write_log_entry(self) -> None:
        """1行分のログエントリを書き込み"""
        now = datetime.now()
        elapsed = time.time() - self._start_time if self._start_time else 0.0

        row = [
            now.isoformat(timespec='milliseconds'),
            f"{time.time():.3f}",
            f"{elapsed:.1f}",
        ]

        # 帯域パワー
        latest_values = self._data_buffer.get_latest_band_values()
        for band in self._registry.get_all():
            value = latest_values.get(band.name)
            row.append(f"{value:.4f}" if value is not None else "")

        # Focus Score
        if self._focus_service:
            result = self._focus_service.last_result
            if result and result.is_valid:
                row.append(f"{result.score:.4f}")
                row.append(result.trend)
            else:
                row.extend(["", ""])

        # ベースラインと閾値状態
        if self._feedback_service:
            # ベースライン
            baselines = self._feedback_service.analyzer.get_all_baselines()
            for band in self._registry.get_all():
                value = baselines.get(band.name)
                row.append(f"{value:.4f}" if value is not None else "")

            # 閾値状態
            states = self._feedback_service.get_all_states()
            for band in self._registry.get_all():
                state = states.get(band.name)
                if state:
                    row.append("good" if state.is_good_state else "bad")
                else:
                    row.append("")
            row.append("good" if self._feedback_service.is_good_state else "bad")

        # センサーデータ
        sensor_config = self._data_buffer.sensor_config
        if sensor_config.motion_enabled or sensor_config.device_status_enabled or sensor_config.events_enabled:
            # 加速度
            acc = self._data_buffer.get_latest_accelerometer()
            if acc:
                row.extend([f"{acc.x:.4f}", f"{acc.y:.4f}", f"{acc.z:.4f}"])
            else:
                row.extend(["", "", ""])

            # ジャイロ
            gyro = self._data_buffer.get_latest_gyroscope()
            if gyro:
                row.extend([f"{gyro.x:.4f}", f"{gyro.y:.4f}", f"{gyro.z:.4f}"])
            else:
                row.extend(["", "", ""])

            # 信号品質
            sq = self._data_buffer.signal_quality
            row.extend([
                "1" if sq.tp9 else "0",
                "1" if sq.af7 else "0",
                "1" if sq.af8 else "0",
                "1" if sq.tp10 else "0",
                "1" if sq.all_good else "0",
            ])

            # バッテリー
            batt = self._data_buffer.battery_info
            row.extend([
                f"{batt.charge_percent:.1f}" if batt.charge_percent > 0 else "",
                f"{batt.temperature:.1f}" if batt.temperature > 0 else "",
            ])

            # イベント
            event = self._data_buffer.event_state
            row.extend([
                "1" if event.blink else "0",
                "1" if event.jaw_clench else "0",
                "1" if event.touching_forehead else "0",
            ])

        # セッションID
        row.append(self._writer.session_id or "")

        self._writer.write_row(row)

    @property
    def is_running(self) -> bool:
        """記録中かどうか"""
        return self._running

    @property
    def session_id(self) -> Optional[str]:
        """現在のセッションID"""
        return self._writer.session_id

    @property
    def file_path(self) -> Optional[str]:
        """現在のログファイルパス"""
        path = self._writer.file_path
        return str(path) if path else None
