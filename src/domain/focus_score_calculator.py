"""
Focus Score計算モジュール - 集中力評価指標

計算式: Focus Score = Log(Low Beta Power) / Log(Theta Power)

論文に基づく集中力・ゾーン状態の評価指標を計算する。
"""
import math
from dataclasses import dataclass
from typing import Optional


@dataclass
class FocusScoreResult:
    """Focus Score計算結果"""
    score: float               # Focus Score値
    low_beta_power: float      # Low Beta パワー
    theta_power: float         # Theta パワー
    is_valid: bool             # 有効な計算結果かどうか
    trend: str                 # トレンド ("up", "down", "stable")
    error_message: Optional[str] = None


class FocusScoreCalculator:
    """
    Focus Score計算器

    計算式: Focus Score = Log(Low Beta Power) / Log(Theta Power)

    ゼロ除算対策:
    - Theta = 0 の場合: スコアを最大値にクリップ
    - Low Beta = 0 の場合: スコアを0に設定
    - 負の値対策: 絶対値を使用
    """

    MIN_POWER_THRESHOLD = 1e-10  # ゼロ除算防止用の最小値
    MAX_SCORE = 3.0              # スコア上限
    MIN_SCORE = 0.0              # スコア下限
    TREND_THRESHOLD = 0.05       # トレンド判定閾値

    def __init__(
        self,
        smoothing_factor: float = 0.3,
        use_natural_log: bool = True
    ):
        """
        Args:
            smoothing_factor: 指数移動平均の平滑化係数 (0.0-1.0)
            use_natural_log: True: ln, False: log10
        """
        self._smoothing = smoothing_factor
        self._use_natural_log = use_natural_log
        self._last_score: Optional[float] = None
        self._previous_score: Optional[float] = None

    def calculate(
        self,
        low_beta_power: float,
        theta_power: float
    ) -> FocusScoreResult:
        """
        Focus Scoreを計算

        Args:
            low_beta_power: Low Beta帯域パワー
            theta_power: Theta帯域パワー

        Returns:
            FocusScoreResult: 計算結果
        """
        # 入力値の検証とクリッピング
        low_beta = max(self.MIN_POWER_THRESHOLD, abs(low_beta_power))
        theta = max(self.MIN_POWER_THRESHOLD, abs(theta_power))

        # ログ関数の選択
        log_func = math.log if self._use_natural_log else math.log10

        try:
            log_low_beta = log_func(low_beta)
            log_theta = log_func(theta)

            # ゼロ除算チェック
            if abs(log_theta) < self.MIN_POWER_THRESHOLD:
                raw_score = self.MAX_SCORE if log_low_beta > 0 else self.MIN_SCORE
            else:
                raw_score = log_low_beta / log_theta

            # スコアのクリッピング
            clipped_score = max(self.MIN_SCORE, min(self.MAX_SCORE, raw_score))

            # 平滑化（急激な変動を抑制）
            if self._last_score is not None:
                smoothed_score = (
                    self._smoothing * clipped_score +
                    (1 - self._smoothing) * self._last_score
                )
            else:
                smoothed_score = clipped_score

            # トレンド判定
            trend = self._calculate_trend(smoothed_score)

            # 状態更新
            self._previous_score = self._last_score
            self._last_score = smoothed_score

            return FocusScoreResult(
                score=smoothed_score,
                low_beta_power=low_beta_power,
                theta_power=theta_power,
                is_valid=True,
                trend=trend
            )

        except (ValueError, ZeroDivisionError) as e:
            return FocusScoreResult(
                score=0.0,
                low_beta_power=low_beta_power,
                theta_power=theta_power,
                is_valid=False,
                trend="stable",
                error_message=str(e)
            )

    def _calculate_trend(self, current_score: float) -> str:
        """
        スコアのトレンドを判定

        Args:
            current_score: 現在のスコア

        Returns:
            str: "up", "down", or "stable"
        """
        if self._last_score is None:
            return "stable"

        diff = current_score - self._last_score

        if diff > self.TREND_THRESHOLD:
            return "up"
        elif diff < -self.TREND_THRESHOLD:
            return "down"
        else:
            return "stable"

    def reset(self) -> None:
        """平滑化状態をリセット"""
        self._last_score = None
        self._previous_score = None

    @property
    def last_score(self) -> Optional[float]:
        """最新のスコア"""
        return self._last_score

    @property
    def smoothing_factor(self) -> float:
        """平滑化係数"""
        return self._smoothing

    @smoothing_factor.setter
    def smoothing_factor(self, value: float) -> None:
        """平滑化係数を設定"""
        self._smoothing = max(0.0, min(1.0, value))
