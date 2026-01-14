"""
FFT解析モジュール - 生EEGデータから周波数帯域パワーを抽出

NumPyのFFTを使用し、指定した周波数帯域のパワーを計算する。
"""
import numpy as np
from typing import Optional


class FFTBandExtractor:
    """
    FFTを用いた周波数帯域パワー抽出器

    生EEGデータから特定の周波数帯域（例: Low Beta 12-15Hz）の
    パワーを計算する。
    """

    def __init__(
        self,
        sample_rate: int = 256,
        window_size: int = 256
    ):
        """
        Args:
            sample_rate: サンプリングレート (Hz)
            window_size: FFT窓サイズ（サンプル数）
        """
        self._sample_rate = sample_rate
        self._window_size = window_size

        # ハニング窓を事前計算
        self._window = np.hanning(window_size)

        # 周波数ビンを事前計算
        self._freqs = np.fft.rfftfreq(window_size, 1.0 / sample_rate)

    def extract_band_power(
        self,
        eeg_data: np.ndarray,
        freq_low: float,
        freq_high: float,
        use_log: bool = False
    ) -> Optional[float]:
        """
        指定周波数帯域のパワーを抽出

        Args:
            eeg_data: EEG時系列データ（1次元配列）
            freq_low: 下限周波数 (Hz)
            freq_high: 上限周波数 (Hz)
            use_log: True の場合、対数スケール（log10）で返す

        Returns:
            float: 帯域パワー（生値またはlog10スケール）、データ不足時はNone
        """
        if len(eeg_data) < self._window_size:
            return None

        # 最新のwindow_sizeサンプルを使用
        segment = eeg_data[-self._window_size:]

        # ハニング窓を適用
        windowed = segment * self._window

        # FFT実行（実数入力用）
        fft_result = np.fft.rfft(windowed)

        # パワースペクトル密度を計算
        psd = np.abs(fft_result) ** 2

        # 指定帯域のインデックスを取得
        band_mask = (self._freqs >= freq_low) & (self._freqs <= freq_high)

        if not np.any(band_mask):
            return None

        # 帯域内のパワーを積分（平均）
        band_power = np.mean(psd[band_mask])

        # 対数スケール変換（オプション）
        if use_log:
            if band_power > 0:
                return np.log10(band_power + 1e-10)
            else:
                return -10.0  # 最小値

        # 生パワー値を返す（Focus Score計算用）
        return band_power

    def extract_multiple_bands(
        self,
        eeg_data: np.ndarray,
        bands: dict
    ) -> dict:
        """
        複数の周波数帯域のパワーを一度に抽出

        Args:
            eeg_data: EEG時系列データ
            bands: {名前: (下限Hz, 上限Hz)} の辞書

        Returns:
            dict: {名前: パワー値} の辞書
        """
        result = {}
        for name, (low, high) in bands.items():
            result[name] = self.extract_band_power(eeg_data, low, high)
        return result

    @property
    def sample_rate(self) -> int:
        """サンプリングレート"""
        return self._sample_rate

    @property
    def window_size(self) -> int:
        """FFT窓サイズ"""
        return self._window_size

    @property
    def frequency_resolution(self) -> float:
        """周波数分解能 (Hz)"""
        return self._sample_rate / self._window_size
