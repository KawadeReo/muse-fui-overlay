"""
コアクラス: シグナル、バッファ、データ処理
"""
import math
import time
from typing import Optional, Dict, List
from collections import deque

import numpy as np
from PyQt5.QtCore import pyqtSignal, QObject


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
