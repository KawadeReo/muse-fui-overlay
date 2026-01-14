"""
Focus Scoreサービス - 集中力評価指標の計算・管理

EEGDataBufferからデータを取得し、リアルタイムで
Focus Scoreを計算・提供する。
"""
import threading
from collections import deque
from typing import Optional, Callable, List, Deque

import numpy as np

from ..domain.focus_score_calculator import FocusScoreCalculator, FocusScoreResult
from ..domain.fft_analyzer import FFTBandExtractor
from .data_buffer import EEGDataBuffer


class FocusScoreService:
    """
    Focus Score計算サービス

    EEGDataBufferからデータを取得し、リアルタイムで
    Focus Scoreを計算・提供する。
    """

    def __init__(
        self,
        data_buffer: EEGDataBuffer,
        calculator: FocusScoreCalculator,
        fft_extractor: FFTBandExtractor,
        history_size: int = 100,
        low_beta_freq_low: float = 12.0,
        low_beta_freq_high: float = 15.0,
        theta_freq_low: float = 4.0,
        theta_freq_high: float = 8.0
    ):
        """
        Args:
            data_buffer: EEGデータバッファ
            calculator: Focus Score計算器
            fft_extractor: FFT帯域抽出器
            history_size: スコア履歴の最大サイズ
            low_beta_freq_low: Low Beta帯域下限 (Hz)
            low_beta_freq_high: Low Beta帯域上限 (Hz)
            theta_freq_low: Theta帯域下限 (Hz)
            theta_freq_high: Theta帯域上限 (Hz)
        """
        self._buffer = data_buffer
        self._calculator = calculator
        self._fft = fft_extractor
        self._low_beta_low = low_beta_freq_low
        self._low_beta_high = low_beta_freq_high
        self._theta_low = theta_freq_low
        self._theta_high = theta_freq_high
        self._lock = threading.Lock()

        # Focus Scoreの履歴
        self._score_history: Deque[float] = deque(maxlen=history_size)
        self._last_result: Optional[FocusScoreResult] = None

        # コールバック
        self._on_score_update: Optional[Callable[[FocusScoreResult], None]] = None

    def calculate_current(self) -> Optional[FocusScoreResult]:
        """
        現在のFocus Scoreを計算

        AF7/AF8チャンネルからFFTでLow BetaとThetaを計算し、
        論文準拠の計算式でスコアを算出する。

        Returns:
            Optional[FocusScoreResult]: 計算結果、またはNone
        """
        with self._lock:
            # 生EEGからLow Betaパワーを抽出
            low_beta = self._extract_low_beta_from_raw()

            # 生EEGからThetaパワーを抽出（OSCではなくFFT計算）
            theta = self._extract_theta_from_raw()

            if low_beta is None or theta is None:
                return None

            # Focus Scoreを計算
            result = self._calculator.calculate(low_beta, theta)

            if result.is_valid:
                self._score_history.append(result.score)
                self._last_result = result

                # コールバック通知
                if self._on_score_update:
                    self._on_score_update(result)

            return result

    def _extract_low_beta_from_raw(self) -> Optional[float]:
        """
        生EEGからLow Beta (12-15Hz) パワーを抽出

        AF7, AF8チャネル（前頭部）の平均を使用。

        Returns:
            Optional[float]: Low Betaパワー、またはNone
        """
        eeg_data = self._buffer.get_eeg_data()

        # AF7, AF8チャネルを取得
        af7 = eeg_data.get("AF7")
        af8 = eeg_data.get("AF8")

        if af7 is None or af8 is None:
            return None

        if len(af7) < self._fft.window_size or len(af8) < self._fft.window_size:
            return None

        # 前頭部チャネルの平均を計算
        combined = (af7 + af8) / 2

        # FFTでLow Betaパワーを抽出
        return self._fft.extract_band_power(
            combined,
            self._low_beta_low,
            self._low_beta_high
        )

    def _extract_theta_from_raw(self) -> Optional[float]:
        """
        生EEGからTheta (4-8Hz) パワーを抽出

        AF7, AF8チャネル（前頭部）の平均を使用。
        Low Betaと同じデータソースから計算し、一貫性を確保。

        Returns:
            Optional[float]: Thetaパワー（生値）、またはNone
        """
        eeg_data = self._buffer.get_eeg_data()

        # AF7, AF8チャネルを取得
        af7 = eeg_data.get("AF7")
        af8 = eeg_data.get("AF8")

        if af7 is None or af8 is None:
            return None

        if len(af7) < self._fft.window_size or len(af8) < self._fft.window_size:
            return None

        # 前頭部チャネルの平均を計算
        combined = (af7 + af8) / 2

        # FFTでThetaパワーを抽出（生パワー値）
        return self._fft.extract_band_power(
            combined,
            self._theta_low,
            self._theta_high
        )

    def get_history(self) -> List[float]:
        """
        スコア履歴を取得

        Returns:
            List[float]: スコア履歴のリスト
        """
        with self._lock:
            return list(self._score_history)

    def set_update_callback(
        self,
        callback: Callable[[FocusScoreResult], None]
    ) -> None:
        """
        更新コールバックを設定

        Args:
            callback: スコア更新時に呼び出される関数
        """
        self._on_score_update = callback

    def reset(self) -> None:
        """状態をリセット"""
        with self._lock:
            self._score_history.clear()
            self._last_result = None
            self._calculator.reset()

    @property
    def last_result(self) -> Optional[FocusScoreResult]:
        """最新の計算結果"""
        with self._lock:
            return self._last_result

    @property
    def last_score(self) -> Optional[float]:
        """最新のスコア"""
        with self._lock:
            return self._last_result.score if self._last_result else None

    @property
    def is_ready(self) -> bool:
        """
        計算準備完了かどうか

        FFTに必要なサンプル数が揃っているかを確認。
        """
        eeg_data = self._buffer.get_eeg_data()
        af7 = eeg_data.get("AF7")
        af8 = eeg_data.get("AF8")

        if af7 is None or af8 is None:
            return False

        return (
            len(af7) >= self._fft.window_size and
            len(af8) >= self._fft.window_size
        )
