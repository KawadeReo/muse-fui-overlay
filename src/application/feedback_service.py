"""
フィードバックサービス - ニューロフィードバック判定

動的閾値分析を使用して良好状態を判定し、
状態変化時にコールバックを発火する。
"""
from typing import Callable, Optional, Dict

from ..domain.band_registry import BandRegistry
from ..domain.threshold_analyzer import DynamicThresholdAnalyzer
from ..domain.models import ThresholdState, TargetDirection


class FeedbackService:
    """
    ニューロフィードバック判定サービス

    各帯域の状態を総合的に評価し、
    良好状態への移行・離脱時にコールバックを発火する。
    """

    def __init__(
        self,
        band_registry: BandRegistry,
        threshold_analyzer: DynamicThresholdAnalyzer,
        on_good_state: Optional[Callable[[], None]] = None,
        on_bad_state: Optional[Callable[[], None]] = None
    ):
        """
        Args:
            band_registry: 周波数帯域レジストリ
            threshold_analyzer: 動的閾値分析器
            on_good_state: 良好状態になったときのコールバック
            on_bad_state: 良好状態から離脱したときのコールバック
        """
        self._registry = band_registry
        self._analyzer = threshold_analyzer
        self._on_good_state = on_good_state
        self._on_bad_state = on_bad_state
        self._last_overall_state: Optional[bool] = None
        self._band_states: Dict[str, ThresholdState] = {}

    def process(self, band_data: Dict[str, float]) -> bool:
        """
        データを処理し、フィードバックを判定

        Args:
            band_data: {band_name: value} のマッピング

        Returns:
            bool: 総合的に良好状態かどうか
        """
        # 各帯域の状態を更新
        for band_name, value in band_data.items():
            band = self._registry.get_optional(band_name)
            if band:
                state = self._analyzer.update(band, value)
                self._band_states[band_name] = state

        # 総合的な良好状態を評価
        is_good = self._evaluate_overall_state()

        # 状態変化時のみコールバック実行
        if is_good != self._last_overall_state:
            if is_good and self._on_good_state:
                self._on_good_state()
            elif not is_good and self._on_bad_state:
                self._on_bad_state()

            self._last_overall_state = is_good

        return is_good

    def _evaluate_overall_state(self) -> bool:
        """
        総合的な良好状態を評価

        全ての帯域が良好状態の場合に総合的に良好とする。
        ただし、十分なデータがない場合はFalseを返す。

        Returns:
            bool: 総合的に良好状態かどうか
        """
        if not self._band_states:
            return False

        # 全ての帯域が良好状態かチェック
        for state in self._band_states.values():
            if not state.is_good_state:
                return False

        return True

    def process_single_band(self, band_name: str, value: float) -> Optional[ThresholdState]:
        """
        単一帯域のデータを処理

        Args:
            band_name: 帯域名
            value: パワー値

        Returns:
            Optional[ThresholdState]: 閾値状態、または None
        """
        band = self._registry.get_optional(band_name)
        if not band:
            return None

        state = self._analyzer.update(band, value)
        self._band_states[band_name] = state

        # 総合状態を再評価してコールバックを発火
        is_good = self._evaluate_overall_state()
        if is_good != self._last_overall_state:
            if is_good and self._on_good_state:
                self._on_good_state()
            elif not is_good and self._on_bad_state:
                self._on_bad_state()
            self._last_overall_state = is_good

        return state

    def get_band_state(self, band_name: str) -> Optional[ThresholdState]:
        """
        特定帯域の状態を取得

        Args:
            band_name: 帯域名

        Returns:
            Optional[ThresholdState]: 閾値状態、または None
        """
        return self._band_states.get(band_name)

    def get_all_states(self) -> Dict[str, ThresholdState]:
        """
        全帯域の状態を取得

        Returns:
            Dict[str, ThresholdState]: {band_name: state} のマッピング
        """
        return dict(self._band_states)

    def reset(self) -> None:
        """状態をリセット"""
        self._band_states.clear()
        self._last_overall_state = None
        self._analyzer.reset()

    def set_callbacks(
        self,
        on_good_state: Optional[Callable[[], None]] = None,
        on_bad_state: Optional[Callable[[], None]] = None
    ) -> None:
        """
        コールバックを設定

        Args:
            on_good_state: 良好状態になったときのコールバック
            on_bad_state: 良好状態から離脱したときのコールバック
        """
        self._on_good_state = on_good_state
        self._on_bad_state = on_bad_state

    @property
    def is_good_state(self) -> bool:
        """現在の総合状態"""
        return self._last_overall_state or False

    @property
    def analyzer(self) -> DynamicThresholdAnalyzer:
        """閾値分析器"""
        return self._analyzer
