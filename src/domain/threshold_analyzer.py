"""
動的閾値分析 - 音声フィードバック判定用

ベースラインを移動平均で動的計算し、
帯域ごとのtarget_directionに基づいて良好状態を判定する。
"""
from collections import deque
from typing import Dict, Optional

from .models import FrequencyBand, ThresholdState, TargetDirection


class DynamicThresholdAnalyzer:
    """
    動的閾値分析

    各帯域のベースラインを移動平均で計算し、
    現在値との比較で良好状態を判定する。
    """

    def __init__(
        self,
        window_size: int = 30,
        sensitivity: float = 0.15
    ):
        """
        Args:
            window_size: ベースライン計算用サンプル数
            sensitivity: 閾値感度（0.0-1.0）
        """
        self._window_size = window_size
        self._sensitivity = sensitivity
        self._history: Dict[str, deque] = {}
        self._baselines: Dict[str, float] = {}

    def update(self, band: FrequencyBand, value: float) -> ThresholdState:
        """
        値を更新し、閾値状態を返す

        Args:
            band: 周波数帯域
            value: 現在のパワー値

        Returns:
            ThresholdState: 閾値状態
        """
        band_name = band.name

        # 履歴を初期化（必要に応じて）
        if band_name not in self._history:
            self._history[band_name] = deque(maxlen=self._window_size)
            self._baselines[band_name] = value

        # 履歴に追加
        self._history[band_name].append(value)

        # ベースラインを更新（移動平均）
        if len(self._history[band_name]) > 0:
            self._baselines[band_name] = sum(self._history[band_name]) / len(self._history[band_name])

        baseline = self._baselines[band_name]
        threshold = baseline

        # 良好状態を判定
        is_good = self._is_good_state(band, value, threshold)

        return ThresholdState(
            band_name=band_name,
            baseline=baseline,
            current_threshold=threshold,
            current_value=value,
            is_good_state=is_good
        )

    def _is_good_state(
        self,
        band: FrequencyBand,
        value: float,
        threshold: float
    ) -> bool:
        """
        帯域のtarget_directionに基づいて良好状態を判定

        Args:
            band: 周波数帯域
            value: 現在値
            threshold: 閾値

        Returns:
            bool: 良好状態かどうか
        """
        if threshold == 0:
            return False

        margin = threshold * self._sensitivity

        if band.target_direction == TargetDirection.DECREASE:
            # Theta: 低いほど良い（閾値より下なら良好）
            return value < threshold - margin

        elif band.target_direction == TargetDirection.INCREASE:
            # Beta/SMR: 高いほど良い（閾値より上なら良好）
            return value > threshold + margin

        else:  # BALANCE
            # Alpha: 閾値付近がベスト
            lower = threshold - margin
            upper = threshold + margin
            return lower <= value <= upper

    def get_baseline(self, band_name: str) -> Optional[float]:
        """
        特定帯域のベースラインを取得

        Args:
            band_name: 帯域名

        Returns:
            Optional[float]: ベースライン、または None
        """
        return self._baselines.get(band_name)

    def get_all_baselines(self) -> Dict[str, float]:
        """
        全帯域のベースラインを取得

        Returns:
            Dict[str, float]: {band_name: baseline} のマッピング
        """
        return dict(self._baselines)

    def reset(self, band_name: Optional[str] = None) -> None:
        """
        ベースラインをリセット

        Args:
            band_name: リセットする帯域名（Noneの場合は全帯域）
        """
        if band_name is None:
            self._history.clear()
            self._baselines.clear()
        elif band_name in self._history:
            self._history[band_name].clear()
            del self._baselines[band_name]

    @property
    def window_size(self) -> int:
        """ウィンドウサイズ"""
        return self._window_size

    @property
    def sensitivity(self) -> float:
        """感度"""
        return self._sensitivity

    def set_sensitivity(self, sensitivity: float) -> None:
        """
        感度を設定

        Args:
            sensitivity: 新しい感度（0.0-1.0）
        """
        self._sensitivity = max(0.0, min(1.0, sensitivity))
