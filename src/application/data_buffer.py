"""
EEGデータバッファ - スレッドセーフなデータ管理

BandRegistryと連携し、動的に帯域バッファを管理する。
"""
import threading
from collections import deque
from typing import Dict, Optional, List, Any

import numpy as np

from ..domain.band_registry import BandRegistry
from ..domain.models import (
    MovingAverageConfig,
    SensorConfig,
    MotionSample,
    SignalQuality,
    BatteryInfo,
    EventState,
)


class EEGDataBuffer:
    """
    汎用的なEEGデータバッファ

    BandRegistryから動的に帯域を取得し、それぞれのバッファを管理する。
    スレッドセーフなアクセスを保証。
    """

    def __init__(
        self,
        band_registry: BandRegistry,
        max_band_samples: int = 100,
        max_eeg_points: int = 500,
        moving_average_config: Optional[MovingAverageConfig] = None,
        sensor_config: Optional[SensorConfig] = None
    ):
        """
        Args:
            band_registry: 周波数帯域レジストリ
            max_band_samples: 帯域パワーの最大サンプル数
            max_eeg_points: EEG生データの最大サンプル数
            moving_average_config: 移動平均設定（Noneの場合は移動平均なし）
            sensor_config: センサー設定（Noneの場合はデフォルト設定）
        """
        self._registry = band_registry
        self._lock = threading.Lock()

        # 帯域パワーバッファ（レジストリから動的に初期化）
        self._band_data: Dict[str, deque] = {}
        for band in band_registry.get_all():
            self._band_data[band.name] = deque(maxlen=max_band_samples)

        # EEGチャネルバッファ
        self._eeg_channels = ["TP9", "AF7", "AF8", "TP10"]
        self._eeg_data: Dict[str, deque] = {
            channel: deque(maxlen=max_eeg_points)
            for channel in self._eeg_channels
        }

        # コールバック（データ更新時の通知用）
        self._on_band_update: Optional[callable] = None

        # 移動平均設定
        self._ma_config = moving_average_config
        self._band_ma_buffers: Optional[Dict[str, deque]] = None
        self._eeg_ma_buffers: Optional[Dict[str, deque]] = None

        if moving_average_config and moving_average_config.enabled:
            # 帯域パワー用の移動平均バッファ
            self._band_ma_buffers = {
                band.name: deque(maxlen=moving_average_config.band_window_size)
                for band in band_registry.get_all()
            }
            # EEG生データ用の移動平均バッファ
            self._eeg_ma_buffers = {
                channel: deque(maxlen=moving_average_config.eeg_window_size)
                for channel in self._eeg_channels
            }

        # === センサーデータバッファ ===
        self._sensor_config = sensor_config or SensorConfig()
        max_motion = self._sensor_config.max_motion_samples

        # モーションセンサーバッファ
        self._accelerometer: deque = deque(maxlen=max_motion)
        self._gyroscope: deque = deque(maxlen=max_motion)

        # デバイス状態
        self._signal_quality: SignalQuality = SignalQuality()
        self._battery_info: BatteryInfo = BatteryInfo()

        # イベント状態
        self._event_state: EventState = EventState()

        # イベントコールバック
        self._on_blink: Optional[callable] = None
        self._on_jaw_clench: Optional[callable] = None

    def set_band_update_callback(self, callback: callable) -> None:
        """
        帯域データ更新時のコールバックを設定

        Args:
            callback: コールバック関数 (band_name: str, value: float) -> None
        """
        self._on_band_update = callback

    def _calculate_moving_average(self, buffer: deque) -> float:
        """
        dequeから移動平均を計算

        Args:
            buffer: データバッファ

        Returns:
            float: 移動平均値
        """
        if not buffer:
            return 0.0
        return sum(buffer) / len(buffer)

    def update_band(self, band_name: str, value: float) -> None:
        """
        帯域データを更新（移動平均対応）

        Args:
            band_name: 帯域名
            value: パワー値
        """
        final_value = value

        with self._lock:
            if band_name in self._band_data:
                # 移動平均が有効な場合
                if self._band_ma_buffers and band_name in self._band_ma_buffers:
                    self._band_ma_buffers[band_name].append(value)
                    smoothed_value = self._calculate_moving_average(
                        self._band_ma_buffers[band_name]
                    )
                    self._band_data[band_name].append(smoothed_value)
                    final_value = smoothed_value
                else:
                    # 移動平均なし（従来の動作）
                    self._band_data[band_name].append(value)

        # コールバック通知（ロック外で実行、移動平均適用後の値）
        if self._on_band_update:
            self._on_band_update(band_name, final_value)

    def update_eeg(self, tp9: float, af7: float, af8: float, tp10: float) -> None:
        """
        EEG生データを更新（移動平均対応）

        Args:
            tp9: TP9チャネルの値
            af7: AF7チャネルの値
            af8: AF8チャネルの値
            tp10: TP10チャネルの値
        """
        with self._lock:
            values = {"TP9": tp9, "AF7": af7, "AF8": af8, "TP10": tp10}

            for channel, value in values.items():
                # 移動平均が有効な場合
                if self._eeg_ma_buffers and channel in self._eeg_ma_buffers:
                    self._eeg_ma_buffers[channel].append(value)
                    smoothed_value = self._calculate_moving_average(
                        self._eeg_ma_buffers[channel]
                    )
                    self._eeg_data[channel].append(smoothed_value)
                else:
                    # 移動平均なし（従来の動作）
                    self._eeg_data[channel].append(value)

    def get_band_data(self, band_name: str) -> np.ndarray:
        """
        特定帯域のデータを取得

        Args:
            band_name: 帯域名

        Returns:
            np.ndarray: 帯域パワーの時系列データ
        """
        with self._lock:
            if band_name in self._band_data:
                return np.array(self._band_data[band_name])
            return np.array([])

    def get_all_bands(self) -> Dict[str, np.ndarray]:
        """
        全帯域データを取得

        Returns:
            Dict[str, np.ndarray]: {band_name: data} のマッピング
        """
        with self._lock:
            return {
                name: np.array(data)
                for name, data in self._band_data.items()
            }

    def get_latest_band_values(self) -> Dict[str, Optional[float]]:
        """
        各帯域の最新値を取得

        Returns:
            Dict[str, Optional[float]]: {band_name: latest_value} のマッピング
        """
        with self._lock:
            result = {}
            for name, data in self._band_data.items():
                if len(data) > 0:
                    result[name] = data[-1]
                else:
                    result[name] = None
            return result

    def get_eeg_data(self) -> Dict[str, np.ndarray]:
        """
        EEG生データを取得

        Returns:
            Dict[str, np.ndarray]: {channel_name: data} のマッピング
        """
        with self._lock:
            return {
                channel: np.array(data)
                for channel, data in self._eeg_data.items()
            }

    def get_band_names(self) -> List[str]:
        """
        登録されている帯域名を取得

        Returns:
            List[str]: 帯域名のリスト
        """
        return list(self._band_data.keys())

    def clear(self) -> None:
        """全データをクリア"""
        with self._lock:
            for data in self._band_data.values():
                data.clear()
            for data in self._eeg_data.values():
                data.clear()

    @property
    def registry(self) -> BandRegistry:
        """帯域レジストリを取得"""
        return self._registry

    # === センサーデータ更新メソッド ===

    def set_blink_callback(self, callback: callable) -> None:
        """瞬目検知時のコールバックを設定"""
        self._on_blink = callback

    def set_jaw_clench_callback(self, callback: callable) -> None:
        """顎クレンチ検知時のコールバックを設定"""
        self._on_jaw_clench = callback

    def update_accelerometer(self, x: float, y: float, z: float) -> None:
        """
        加速度センサーデータを更新

        Args:
            x: X軸加速度 (g)
            y: Y軸加速度 (g)
            z: Z軸加速度 (g)
        """
        import time
        sample = MotionSample(x=x, y=y, z=z, timestamp=time.time())
        with self._lock:
            self._accelerometer.append(sample)

    def update_gyroscope(self, x: float, y: float, z: float) -> None:
        """
        ジャイロスコープデータを更新

        Args:
            x: X軸角速度 (deg/s)
            y: Y軸角速度 (deg/s)
            z: Z軸角速度 (deg/s)
        """
        import time
        sample = MotionSample(x=x, y=y, z=z, timestamp=time.time())
        with self._lock:
            self._gyroscope.append(sample)

    def update_signal_quality(self, tp9: int, af7: int, af8: int, tp10: int) -> None:
        """
        信号品質を更新

        Args:
            tp9: TP9チャンネルの信号品質 (0/1)
            af7: AF7チャンネルの信号品質 (0/1)
            af8: AF8チャンネルの信号品質 (0/1)
            tp10: TP10チャンネルの信号品質 (0/1)
        """
        with self._lock:
            self._signal_quality = SignalQuality(
                tp9=bool(tp9),
                af7=bool(af7),
                af8=bool(af8),
                tp10=bool(tp10)
            )

    def update_battery(self, charge: float, fuel: float, adc: float, temp: float) -> None:
        """
        バッテリー情報を更新

        Args:
            charge: 充電率 (%)
            fuel: 燃料ゲージ
            adc: ADC電圧
            temp: 温度 (℃)
        """
        with self._lock:
            self._battery_info = BatteryInfo(
                charge_percent=charge,
                fuel_gauge=fuel,
                adc_voltage=adc,
                temperature=temp
            )

    def update_blink(self, detected: bool) -> None:
        """
        瞬目検知を更新

        Args:
            detected: 瞬目が検知されたか
        """
        with self._lock:
            self._event_state.blink = detected

        # コールバック通知（ロック外で実行）
        if detected and self._on_blink:
            self._on_blink()

    def update_jaw_clench(self, detected: bool) -> None:
        """
        顎クレンチ検知を更新

        Args:
            detected: 顎クレンチが検知されたか
        """
        with self._lock:
            self._event_state.jaw_clench = detected

        # コールバック通知（ロック外で実行）
        if detected and self._on_jaw_clench:
            self._on_jaw_clench()

    def update_touching_forehead(self, touching: bool) -> None:
        """
        接触検知を更新

        Args:
            touching: 額に接触しているか
        """
        with self._lock:
            self._event_state.touching_forehead = touching

    # === センサーデータ取得メソッド ===

    def get_accelerometer_data(self) -> np.ndarray:
        """
        加速度センサーデータを取得

        Returns:
            np.ndarray: (N, 3) 形式の配列 [x, y, z]
        """
        with self._lock:
            if not self._accelerometer:
                return np.array([]).reshape(0, 3)
            return np.array([[s.x, s.y, s.z] for s in self._accelerometer])

    def get_gyroscope_data(self) -> np.ndarray:
        """
        ジャイロスコープデータを取得

        Returns:
            np.ndarray: (N, 3) 形式の配列 [x, y, z]
        """
        with self._lock:
            if not self._gyroscope:
                return np.array([]).reshape(0, 3)
            return np.array([[s.x, s.y, s.z] for s in self._gyroscope])

    def get_latest_accelerometer(self) -> Optional[MotionSample]:
        """加速度センサーの最新値を取得"""
        with self._lock:
            if self._accelerometer:
                return self._accelerometer[-1]
            return None

    def get_latest_gyroscope(self) -> Optional[MotionSample]:
        """ジャイロスコープの最新値を取得"""
        with self._lock:
            if self._gyroscope:
                return self._gyroscope[-1]
            return None

    @property
    def signal_quality(self) -> SignalQuality:
        """信号品質を取得"""
        with self._lock:
            return self._signal_quality

    @property
    def battery_info(self) -> BatteryInfo:
        """バッテリー情報を取得"""
        with self._lock:
            return self._battery_info

    @property
    def event_state(self) -> EventState:
        """イベント状態を取得"""
        with self._lock:
            return self._event_state

    @property
    def sensor_config(self) -> SensorConfig:
        """センサー設定を取得"""
        return self._sensor_config
