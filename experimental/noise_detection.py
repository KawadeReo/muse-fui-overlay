"""
EEG ノイズ検出モジュール

疎結合設計により、各コンポーネントを独立して置き換え可能
- NoiseScoreCalculator: ノイズスコア計算
- AdaptiveThresholdCalculator: 適応的閾値計算
- NoiseHistory: 履歴管理（可視化用）
- NoiseDetector: メインクラス
"""

from abc import ABC, abstractmethod
from collections import deque
from typing import Dict, List, Optional, Tuple
import numpy as np


# === インターフェース定義 ===

class NoiseScoreCalculator(ABC):
    """ノイズスコア計算の基底クラス"""

    @abstractmethod
    def calculate(self, bands: Dict[str, float]) -> float:
        """
        ノイズスコアを計算

        Args:
            bands: 帯域パワー {'delta': 1.2, 'theta': 0.8, 'alpha': 1.0, ...}

        Returns:
            noise_score: 0.0（クリーン）〜 1.0（ノイズ）
        """
        pass

    @abstractmethod
    def get_name(self) -> str:
        """スコアラーの名前を取得"""
        pass

    def get_parameters(self) -> Dict[str, float]:
        """現在のパラメータを取得（オーバーライド可能）"""
        return {}

    def set_parameters(self, **kwargs) -> None:
        """パラメータを設定（オーバーライド可能）"""
        pass


class AdaptiveThresholdCalculator(ABC):
    """適応的閾値計算の基底クラス"""

    @abstractmethod
    def update(self, score: float) -> None:
        """新しいスコアで履歴を更新"""
        pass

    @abstractmethod
    def get_threshold(self) -> float:
        """現在の適応的閾値を取得"""
        pass

    @abstractmethod
    def reset(self) -> None:
        """履歴をリセット"""
        pass

    def get_parameters(self) -> Dict[str, float]:
        """現在のパラメータを取得（オーバーライド可能）"""
        return {}

    def set_parameters(self, **kwargs) -> None:
        """パラメータを設定（オーバーライド可能）"""
        pass


# === スコア計算の具体的な実装 ===

class DeltaRatioScorer(NoiseScoreCalculator):
    """
    Delta/Alpha比率によるノイズスコア

    Deltaパワーが高くAlphaパワーが低い場合、ノイズの可能性が高い
    """

    def __init__(self, ratio_max: float = 3.0):
        """
        Args:
            ratio_max: スコアが1.0になる比率の上限
        """
        self._ratio_max = ratio_max

    def calculate(self, bands: Dict[str, float]) -> float:
        delta = bands.get('delta', 0.0)
        alpha = bands.get('alpha', 0.001)
        ratio = delta / max(alpha, 0.001)
        return min(1.0, ratio / self._ratio_max)

    def get_name(self) -> str:
        return "Delta/Alpha Ratio"

    def get_parameters(self) -> Dict[str, float]:
        return {'ratio_max': self._ratio_max}

    def set_parameters(self, **kwargs) -> None:
        if 'ratio_max' in kwargs:
            self._ratio_max = float(kwargs['ratio_max'])


class ThetaBetaRatioScorer(NoiseScoreCalculator):
    """
    Theta/Beta比率によるノイズスコア

    低周波優位な状態を検出（眠気、アーティファクトの可能性）
    """

    def __init__(self, ratio_max: float = 2.5):
        self._ratio_max = ratio_max

    def calculate(self, bands: Dict[str, float]) -> float:
        theta = bands.get('theta', 0.0)
        beta = bands.get('beta', 0.001)
        ratio = theta / max(beta, 0.001)
        return min(1.0, ratio / self._ratio_max)

    def get_name(self) -> str:
        return "Theta/Beta Ratio"

    def get_parameters(self) -> Dict[str, float]:
        return {'ratio_max': self._ratio_max}

    def set_parameters(self, **kwargs) -> None:
        if 'ratio_max' in kwargs:
            self._ratio_max = float(kwargs['ratio_max'])


class SpectralFlatnessScorer(NoiseScoreCalculator):
    """
    スペクトル平坦度によるノイズスコア

    幾何平均/算術平均で計算。ホワイトノイズは1に近づく
    通常の脳波は特定帯域が優位なため、平坦度は低い
    """

    def __init__(self, flatness_threshold: float = 0.8):
        """
        Args:
            flatness_threshold: スコアが1.0になる平坦度の閾値
        """
        self._flatness_threshold = flatness_threshold

    def calculate(self, bands: Dict[str, float]) -> float:
        values = [max(v, 1e-10) for v in bands.values()]
        if not values:
            return 0.0

        # 幾何平均 / 算術平均 = スペクトル平坦度
        log_values = np.log(values)
        geometric_mean = np.exp(np.mean(log_values))
        arithmetic_mean = np.mean(values)
        flatness = geometric_mean / max(arithmetic_mean, 1e-10)

        # 平坦度が高い（1に近い）= ノイズ的
        return min(1.0, flatness / self._flatness_threshold)

    def get_name(self) -> str:
        return "Spectral Flatness"

    def get_parameters(self) -> Dict[str, float]:
        return {'flatness_threshold': self._flatness_threshold}

    def set_parameters(self, **kwargs) -> None:
        if 'flatness_threshold' in kwargs:
            self._flatness_threshold = float(kwargs['flatness_threshold'])


class HighFrequencyScorer(NoiseScoreCalculator):
    """
    高周波帯域（Gamma）の異常検出

    筋電図（EMG）ノイズはGamma帯域に現れやすい
    """

    def __init__(self, gamma_threshold: float = 2.0):
        """
        Args:
            gamma_threshold: Gammaパワーの正規化閾値
        """
        self._gamma_threshold = gamma_threshold

    def calculate(self, bands: Dict[str, float]) -> float:
        gamma = bands.get('gamma', 0.0)
        alpha = bands.get('alpha', 0.001)

        # GammaとAlphaの比率で評価
        ratio = gamma / max(alpha, 0.001)
        return min(1.0, ratio / self._gamma_threshold)

    def get_name(self) -> str:
        return "High Frequency (Gamma)"

    def get_parameters(self) -> Dict[str, float]:
        return {'gamma_threshold': self._gamma_threshold}

    def set_parameters(self, **kwargs) -> None:
        if 'gamma_threshold' in kwargs:
            self._gamma_threshold = float(kwargs['gamma_threshold'])


class AbsolutePowerScorer(NoiseScoreCalculator):
    """
    絶対値ベースのノイズ検出

    GammaまたはDeltaの絶対値が閾値を超えた場合にノイズと判定
    フィルタ適用後でも残る異常値を検出
    """

    def __init__(self, gamma_max: float = 50.0, delta_max: float = 50.0):
        """
        Args:
            gamma_max: Gammaパワーの上限（これを超えるとスコア1.0）
            delta_max: Deltaパワーの上限（これを超えるとスコア1.0）
        """
        self._gamma_max = gamma_max
        self._delta_max = delta_max

    def calculate(self, bands: Dict[str, float]) -> float:
        gamma = bands.get('gamma', 0.0)
        delta = bands.get('delta', 0.0)

        # GammaまたはDeltaが閾値を超えたらノイズ
        gamma_score = min(1.0, gamma / self._gamma_max)
        delta_score = min(1.0, delta / self._delta_max)

        return max(gamma_score, delta_score)

    def get_name(self) -> str:
        return "Absolute Power"

    def get_parameters(self) -> Dict[str, float]:
        return {'gamma_max': self._gamma_max, 'delta_max': self._delta_max}

    def set_parameters(self, **kwargs) -> None:
        if 'gamma_max' in kwargs:
            self._gamma_max = float(kwargs['gamma_max'])
        if 'delta_max' in kwargs:
            self._delta_max = float(kwargs['delta_max'])


class RelativePowerScorer(NoiseScoreCalculator):
    """
    相対パワーベースのノイズ検出

    GammaまたはDeltaが全パワーの一定割合以上を占める場合にノイズと判定
    帯域バランスの異常を検出
    """

    def __init__(self, gamma_ratio_max: float = 0.4, delta_ratio_max: float = 0.4):
        """
        Args:
            gamma_ratio_max: Gammaの相対パワー上限（40%以上でスコア1.0）
            delta_ratio_max: Deltaの相対パワー上限（40%以上でスコア1.0）
        """
        self._gamma_ratio_max = gamma_ratio_max
        self._delta_ratio_max = delta_ratio_max

    def calculate(self, bands: Dict[str, float]) -> float:
        total = sum(bands.values())
        if total <= 0:
            return 0.0

        gamma_ratio = bands.get('gamma', 0.0) / total
        delta_ratio = bands.get('delta', 0.0) / total

        # GammaまたはDeltaが指定割合以上占めたらノイズ
        gamma_score = min(1.0, gamma_ratio / self._gamma_ratio_max)
        delta_score = min(1.0, delta_ratio / self._delta_ratio_max)

        return max(gamma_score, delta_score)

    def get_name(self) -> str:
        return "Relative Power"

    def get_parameters(self) -> Dict[str, float]:
        return {
            'gamma_ratio_max': self._gamma_ratio_max,
            'delta_ratio_max': self._delta_ratio_max
        }

    def set_parameters(self, **kwargs) -> None:
        if 'gamma_ratio_max' in kwargs:
            self._gamma_ratio_max = float(kwargs['gamma_ratio_max'])
        if 'delta_ratio_max' in kwargs:
            self._delta_ratio_max = float(kwargs['delta_ratio_max'])


class SuddenChangeScorer(NoiseScoreCalculator):
    """
    急変検出スコアラー

    前回値との差分が大きい場合をノイズとして検出
    力み等による瞬間的なスパイクに有効
    """

    def __init__(self, change_threshold: float = 5.0):
        """
        Args:
            change_threshold: 変化量の閾値（この値でスコアが1.0に達する）
        """
        self._change_threshold = change_threshold
        self._previous_total: Optional[float] = None

    def calculate(self, bands: Dict[str, float]) -> float:
        # 全帯域の合計パワー
        current_total = sum(bands.values())

        if self._previous_total is None:
            self._previous_total = current_total
            return 0.0

        # 変化量を計算（増加方向のみ検出）
        change = max(0, current_total - self._previous_total)

        # 相対変化率（前回値に対する増加率）
        if self._previous_total > 0:
            relative_change = change / self._previous_total
        else:
            relative_change = 0.0

        # 前回値を更新
        self._previous_total = current_total

        # 相対変化率でスコア計算
        return min(1.0, relative_change / self._change_threshold)

    def get_name(self) -> str:
        return "Sudden Change"

    def get_parameters(self) -> Dict[str, float]:
        return {'change_threshold': self._change_threshold}

    def set_parameters(self, **kwargs) -> None:
        if 'change_threshold' in kwargs:
            self._change_threshold = float(kwargs['change_threshold'])

    def reset(self) -> None:
        """状態をリセット"""
        self._previous_total = None


class CompositeScorer(NoiseScoreCalculator):
    """
    複数スコアの重み付け統合

    複数のスコアラーを組み合わせて総合的なノイズスコアを算出
    """

    def __init__(self, scorers: List[Tuple[NoiseScoreCalculator, float]]):
        """
        Args:
            scorers: [(NoiseScoreCalculator, weight), ...]
        """
        self._scorers = scorers
        self._update_normalized_weights()

    def _update_normalized_weights(self) -> None:
        """重みを正規化"""
        total_weight = sum(w for _, w in self._scorers)
        if total_weight > 0:
            self._normalized_weights = [(s, w / total_weight) for s, w in self._scorers]
        else:
            self._normalized_weights = [(s, 0.0) for s, _ in self._scorers]

    def calculate(self, bands: Dict[str, float]) -> float:
        total = 0.0
        for scorer, weight in self._normalized_weights:
            total += scorer.calculate(bands) * weight
        return min(1.0, total)

    def get_name(self) -> str:
        return "Composite"

    def get_component_scores(self, bands: Dict[str, float]) -> Dict[str, float]:
        """デバッグ用: 各コンポーネントのスコアを取得"""
        return {
            scorer.get_name(): scorer.calculate(bands)
            for scorer, _ in self._scorers
        }

    def get_scorers(self) -> List[Tuple[NoiseScoreCalculator, float]]:
        """スコアラーリストを取得"""
        return self._scorers.copy()

    def set_weights(self, weights: Dict[str, float]) -> None:
        """
        スコアラーの重みを設定

        Args:
            weights: {スコアラー名: 重み, ...}
        """
        for i, (scorer, _) in enumerate(self._scorers):
            if scorer.get_name() in weights:
                self._scorers[i] = (scorer, weights[scorer.get_name()])
        self._update_normalized_weights()

    def get_parameters(self) -> Dict[str, float]:
        return {
            scorer.get_name(): weight
            for scorer, weight in self._scorers
        }


# === 適応的閾値の具体的な実装 ===

class StatisticalThreshold(AdaptiveThresholdCalculator):
    """
    統計的閾値（平均 + N×標準偏差）

    過去の履歴から平均と標準偏差を計算し、外れ値を検出
    """

    def __init__(
        self,
        history_seconds: float = 10.0,
        sample_rate: float = 10.0,
        n_sigma: float = 2.0,
        min_threshold: float = 0.3,
        max_threshold: float = 0.9
    ):
        """
        Args:
            history_seconds: 履歴を保持する秒数
            sample_rate: サンプリングレート（Hz）
            n_sigma: 閾値 = 平均 + n_sigma × 標準偏差
            min_threshold: 最小閾値
            max_threshold: 最大閾値
        """
        self._history_seconds = history_seconds
        self._sample_rate = sample_rate
        self._n_sigma = n_sigma
        self._min_threshold = min_threshold
        self._max_threshold = max_threshold

        self._history_size = int(history_seconds * sample_rate)
        self._history: deque = deque(maxlen=self._history_size)

    def update(self, score: float) -> None:
        self._history.append(score)

    def get_threshold(self) -> float:
        if len(self._history) < 10:
            return self._min_threshold

        arr = np.array(self._history)
        mean = np.mean(arr)
        std = np.std(arr)
        threshold = mean + self._n_sigma * std

        return float(np.clip(threshold, self._min_threshold, self._max_threshold))

    def reset(self) -> None:
        self._history.clear()

    def get_parameters(self) -> Dict[str, float]:
        return {
            'history_seconds': self._history_seconds,
            'sample_rate': self._sample_rate,
            'n_sigma': self._n_sigma,
            'min_threshold': self._min_threshold,
            'max_threshold': self._max_threshold
        }

    def set_parameters(self, **kwargs) -> None:
        if 'history_seconds' in kwargs:
            self._history_seconds = float(kwargs['history_seconds'])
            self._history_size = int(self._history_seconds * self._sample_rate)
            # dequeのmaxlenを更新するため再作成
            old_data = list(self._history)
            self._history = deque(old_data[-self._history_size:], maxlen=self._history_size)

        if 'sample_rate' in kwargs:
            self._sample_rate = float(kwargs['sample_rate'])
            self._history_size = int(self._history_seconds * self._sample_rate)
            old_data = list(self._history)
            self._history = deque(old_data[-self._history_size:], maxlen=self._history_size)

        if 'n_sigma' in kwargs:
            self._n_sigma = float(kwargs['n_sigma'])

        if 'min_threshold' in kwargs:
            self._min_threshold = float(kwargs['min_threshold'])

        if 'max_threshold' in kwargs:
            self._max_threshold = float(kwargs['max_threshold'])


class MADThreshold(AdaptiveThresholdCalculator):
    """
    中央絶対偏差（MAD）ベースの閾値

    外れ値に対してロバストな閾値計算
    """

    def __init__(
        self,
        history_seconds: float = 10.0,
        sample_rate: float = 10.0,
        n_mad: float = 3.0,
        min_threshold: float = 0.3,
        max_threshold: float = 0.9
    ):
        """
        Args:
            history_seconds: 履歴を保持する秒数
            sample_rate: サンプリングレート（Hz）
            n_mad: 閾値 = 中央値 + n_mad × MAD
            min_threshold: 最小閾値
            max_threshold: 最大閾値
        """
        self._history_seconds = history_seconds
        self._sample_rate = sample_rate
        self._n_mad = n_mad
        self._min_threshold = min_threshold
        self._max_threshold = max_threshold

        self._history_size = int(history_seconds * sample_rate)
        self._history: deque = deque(maxlen=self._history_size)

    def update(self, score: float) -> None:
        self._history.append(score)

    def get_threshold(self) -> float:
        if len(self._history) < 10:
            return self._min_threshold

        arr = np.array(self._history)
        median = np.median(arr)
        mad = np.median(np.abs(arr - median))

        # MADを標準偏差相当に変換（正規分布の場合）
        mad_scaled = mad * 1.4826
        threshold = median + self._n_mad * mad_scaled

        return float(np.clip(threshold, self._min_threshold, self._max_threshold))

    def reset(self) -> None:
        self._history.clear()

    def get_parameters(self) -> Dict[str, float]:
        return {
            'history_seconds': self._history_seconds,
            'sample_rate': self._sample_rate,
            'n_mad': self._n_mad,
            'min_threshold': self._min_threshold,
            'max_threshold': self._max_threshold
        }

    def set_parameters(self, **kwargs) -> None:
        if 'history_seconds' in kwargs:
            self._history_seconds = float(kwargs['history_seconds'])
            self._history_size = int(self._history_seconds * self._sample_rate)
            old_data = list(self._history)
            self._history = deque(old_data[-self._history_size:], maxlen=self._history_size)

        if 'sample_rate' in kwargs:
            self._sample_rate = float(kwargs['sample_rate'])
            self._history_size = int(self._history_seconds * self._sample_rate)
            old_data = list(self._history)
            self._history = deque(old_data[-self._history_size:], maxlen=self._history_size)

        if 'n_mad' in kwargs:
            self._n_mad = float(kwargs['n_mad'])

        if 'min_threshold' in kwargs:
            self._min_threshold = float(kwargs['min_threshold'])

        if 'max_threshold' in kwargs:
            self._max_threshold = float(kwargs['max_threshold'])


class FixedThreshold(AdaptiveThresholdCalculator):
    """
    固定閾値（適応なし）

    比較用・デバッグ用のシンプルな閾値
    """

    def __init__(self, threshold: float = 0.5):
        self._threshold = threshold

    def update(self, score: float) -> None:
        pass

    def get_threshold(self) -> float:
        return self._threshold

    def reset(self) -> None:
        pass

    def get_parameters(self) -> Dict[str, float]:
        return {'threshold': self._threshold}

    def set_parameters(self, **kwargs) -> None:
        if 'threshold' in kwargs:
            self._threshold = float(kwargs['threshold'])


# === 履歴管理 ===

class NoiseHistory:
    """
    ノイズ検出履歴の管理（可視化用）

    スコア、閾値、検出フラグ、タイムスタンプを保持
    """

    def __init__(self, max_samples: int = 300):
        """
        Args:
            max_samples: 保持する最大サンプル数
        """
        self._max_samples = max_samples
        self._scores: deque = deque(maxlen=max_samples)
        self._thresholds: deque = deque(maxlen=max_samples)
        self._is_noise_flags: deque = deque(maxlen=max_samples)
        self._timestamps: deque = deque(maxlen=max_samples)
        self._component_scores: deque = deque(maxlen=max_samples)

    def add(
        self,
        score: float,
        threshold: float,
        is_noise: bool,
        timestamp: float,
        component_scores: Optional[Dict[str, float]] = None
    ) -> None:
        """
        履歴に新しいエントリを追加

        Args:
            score: 総合ノイズスコア
            threshold: 使用された閾値
            is_noise: ノイズ検出フラグ
            timestamp: タイムスタンプ
            component_scores: 各コンポーネントのスコア（オプション）
        """
        self._scores.append(score)
        self._thresholds.append(threshold)
        self._is_noise_flags.append(is_noise)
        self._timestamps.append(timestamp)
        self._component_scores.append(component_scores or {})

    def get_arrays(self) -> Dict[str, np.ndarray]:
        """NumPy配列として取得（グラフ描画用）"""
        return {
            'scores': np.array(self._scores) if self._scores else np.array([]),
            'thresholds': np.array(self._thresholds) if self._thresholds else np.array([]),
            'is_noise': np.array(self._is_noise_flags) if self._is_noise_flags else np.array([]),
            'timestamps': np.array(self._timestamps) if self._timestamps else np.array([])
        }

    def get_component_scores_history(self) -> List[Dict[str, float]]:
        """コンポーネントスコアの履歴を取得"""
        return list(self._component_scores)

    def clear(self) -> None:
        """履歴をクリア"""
        self._scores.clear()
        self._thresholds.clear()
        self._is_noise_flags.clear()
        self._timestamps.clear()
        self._component_scores.clear()

    def __len__(self) -> int:
        return len(self._scores)


# === メインクラス ===

class NoiseDetector:
    """
    ノイズ検出のメインクラス

    スコア計算、閾値判定、履歴管理を統合
    """

    def __init__(
        self,
        scorer: Optional[NoiseScoreCalculator] = None,
        threshold_calculator: Optional[AdaptiveThresholdCalculator] = None,
        history_size: int = 300
    ):
        """
        Args:
            scorer: ノイズスコア計算器（Noneの場合デフォルト設定）
            threshold_calculator: 閾値計算器（Noneの場合デフォルト設定）
            history_size: 履歴の最大サイズ
        """
        # デフォルト設定
        if scorer is None:
            scorer = CompositeScorer([
                (DeltaRatioScorer(ratio_max=3.0), 0.6),
                (SpectralFlatnessScorer(flatness_threshold=0.8), 0.4)
            ])
        if threshold_calculator is None:
            threshold_calculator = StatisticalThreshold(
                history_seconds=10.0,
                sample_rate=10.0,
                n_sigma=2.0
            )

        self._scorer = scorer
        self._threshold_calculator = threshold_calculator
        self._history = NoiseHistory(max_samples=history_size)

        self._enabled = True
        self._last_score = 0.0
        self._last_threshold = 0.5
        self._is_noise = False
        self._last_component_scores: Dict[str, float] = {}

    def detect(self, bands: Dict[str, float], timestamp: float) -> bool:
        """
        ノイズ検出を実行

        Args:
            bands: 帯域パワー {'delta': ..., 'theta': ..., ...}
            timestamp: タイムスタンプ

        Returns:
            is_noise: True = ノイズ検出
        """
        if not self._enabled:
            return False

        # スコア計算
        score = self._scorer.calculate(bands)
        self._last_score = score

        # コンポーネントスコア取得（CompositeScorer の場合）
        if isinstance(self._scorer, CompositeScorer):
            self._last_component_scores = self._scorer.get_component_scores(bands)
        else:
            self._last_component_scores = {self._scorer.get_name(): score}

        # 閾値更新・取得
        self._threshold_calculator.update(score)
        threshold = self._threshold_calculator.get_threshold()
        self._last_threshold = threshold

        # 判定
        self._is_noise = score > threshold

        # 履歴追加
        self._history.add(
            score=score,
            threshold=threshold,
            is_noise=self._is_noise,
            timestamp=timestamp,
            component_scores=self._last_component_scores
        )

        return self._is_noise

    @property
    def enabled(self) -> bool:
        """ノイズ検出の有効/無効状態"""
        return self._enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        self._enabled = value

    @property
    def last_score(self) -> float:
        """最後に計算されたノイズスコア"""
        return self._last_score

    @property
    def last_threshold(self) -> float:
        """最後に使用された閾値"""
        return self._last_threshold

    @property
    def is_noise(self) -> bool:
        """最後の検出結果"""
        return self._is_noise

    @property
    def last_component_scores(self) -> Dict[str, float]:
        """最後のコンポーネント別スコア"""
        return self._last_component_scores.copy()

    @property
    def history(self) -> NoiseHistory:
        """履歴オブジェクト"""
        return self._history

    @property
    def scorer(self) -> NoiseScoreCalculator:
        """スコアラー"""
        return self._scorer

    @scorer.setter
    def scorer(self, value: NoiseScoreCalculator) -> None:
        self._scorer = value

    @property
    def threshold_calculator(self) -> AdaptiveThresholdCalculator:
        """閾値計算器"""
        return self._threshold_calculator

    @threshold_calculator.setter
    def threshold_calculator(self, value: AdaptiveThresholdCalculator) -> None:
        self._threshold_calculator = value

    def reset(self) -> None:
        """状態をリセット"""
        self._threshold_calculator.reset()
        self._history.clear()
        self._is_noise = False
        self._last_score = 0.0
        self._last_threshold = 0.5
        self._last_component_scores = {}

    def get_status(self) -> Dict:
        """現在の状態を辞書で取得"""
        return {
            'enabled': self._enabled,
            'score': self._last_score,
            'threshold': self._last_threshold,
            'is_noise': self._is_noise,
            'component_scores': self._last_component_scores
        }


# === ファクトリ関数 ===

def create_default_noise_detector(
    delta_ratio_weight: float = 0.25,
    flatness_weight: float = 0.20,
    high_freq_weight: float = 0.20,
    sudden_change_weight: float = 0.35,
    history_seconds: float = 10.0,
    n_sigma: float = 2.0
) -> NoiseDetector:
    """
    デフォルト設定のNoiseDetectorを作成（旧バージョン）

    Args:
        delta_ratio_weight: Delta/Alpha比率スコアの重み（低周波ノイズ検出）
        flatness_weight: スペクトル平坦度スコアの重み（ホワイトノイズ検出）
        high_freq_weight: 高周波スコアの重み（Gamma異常検出）
        sudden_change_weight: 急変スコアの重み（力み等の瞬間的スパイク検出）
        history_seconds: 適応閾値の履歴秒数
        n_sigma: 閾値計算のσ倍数

    Returns:
        NoiseDetector インスタンス
    """
    scorer = CompositeScorer([
        (DeltaRatioScorer(ratio_max=3.0), delta_ratio_weight),
        (SpectralFlatnessScorer(flatness_threshold=0.8), flatness_weight),
        (HighFrequencyScorer(gamma_threshold=1.5), high_freq_weight),
        (SuddenChangeScorer(change_threshold=1.0), sudden_change_weight),  # 急変検出（感度向上）
    ])

    threshold = StatisticalThreshold(
        history_seconds=history_seconds,
        sample_rate=10.0,
        n_sigma=n_sigma,
        min_threshold=0.2,  # より早くノイズ検出
        max_threshold=0.8
    )

    return NoiseDetector(scorer=scorer, threshold_calculator=threshold)


def create_filtered_noise_detector(
    absolute_power_weight: float = 0.30,
    relative_power_weight: float = 0.30,
    sudden_change_weight: float = 0.40,
    history_seconds: float = 5.0,
    n_sigma: float = 2.0
) -> NoiseDetector:
    """
    フィルタ適用後のデータ用NoiseDetectorを作成（新バージョン）

    フィルタ（ハイパス、ローパス、ノッチ）適用後のデータに最適化。
    比率ベースではなく絶対値・相対パワーベースで判定。

    Args:
        absolute_power_weight: 絶対パワースコアの重み
        relative_power_weight: 相対パワースコアの重み
        sudden_change_weight: 急変スコアの重み
        history_seconds: 適応閾値の履歴秒数
        n_sigma: 閾値計算のσ倍数

    Returns:
        NoiseDetector インスタンス
    """
    scorer = CompositeScorer([
        # 絶対値ベース（フィルタ後でも異常値を検出）
        (AbsolutePowerScorer(gamma_max=50.0, delta_max=50.0), absolute_power_weight),
        # 相対パワーベース（帯域バランス異常を検出）
        (RelativePowerScorer(gamma_ratio_max=0.4, delta_ratio_max=0.4), relative_power_weight),
        # 急変検出（瞬間的スパイク）
        (SuddenChangeScorer(change_threshold=2.0), sudden_change_weight),
    ])

    threshold = StatisticalThreshold(
        history_seconds=history_seconds,
        sample_rate=10.0,
        n_sigma=n_sigma,
        min_threshold=0.3,
        max_threshold=0.7
    )

    return NoiseDetector(scorer=scorer, threshold_calculator=threshold)
