"""
ドメインモデル - ビジネスエンティティの定義
"""
from dataclasses import dataclass, field
from typing import Optional, Tuple, List
from enum import Enum


class TargetDirection(Enum):
    """目標方向 - 各帯域の最適化方向"""
    DECREASE = "decrease"   # 低減目標（Theta）
    INCREASE = "increase"   # 増加目標（Beta/SMR）
    BALANCE = "balance"     # バランス維持（Alpha）


class PowerType(Enum):
    """パワー値タイプ - 絶対値/相対値"""
    ABSOLUTE = "absolute"   # 絶対パワー値
    RELATIVE = "relative"   # 相対パワー値


@dataclass(frozen=True)
class FrequencyBand:
    """
    周波数帯域の定義

    拡張性の核となるエンティティ。
    設定ファイルから動的に生成され、システム全体で使用される。
    """
    name: str                           # 内部識別子 ("theta", "alpha", "beta")
    display_name: str                   # 表示名 ("Theta", "Alpha", "Beta")
    color: str                          # 表示色 ("#9B59B6")
    osc_path: str                       # OSCアドレス ("/muse/elements/theta_absolute")
    target_direction: TargetDirection   # 目標方向
    frequency_range: Tuple[int, int]    # 周波数範囲 (Hz) (4, 8)

    @classmethod
    def from_config(cls, config: dict, power_type: 'PowerType' = None) -> 'FrequencyBand':
        """
        設定辞書からインスタンスを生成

        Args:
            config: 設定辞書
            power_type: パワータイプ（osc_path未指定時に自動生成に使用）

        Returns:
            FrequencyBand: 構築されたインスタンス
        """
        # osc_pathが明示的に指定されている場合はそちらを使用
        osc_path = config.get('osc_path')

        if osc_path is None:
            # power_typeに基づいてOSCパスを自動生成
            if power_type is None:
                power_type = PowerType.RELATIVE
            band_name = config['name']
            osc_path = f"/muse/elements/{band_name}_{power_type.value}"

        return cls(
            name=config['name'],
            display_name=config['display_name'],
            color=config['color'],
            osc_path=osc_path,
            target_direction=TargetDirection(config['target_direction']),
            frequency_range=tuple(config['frequency_range'])
        )


@dataclass
class BandPowerSample:
    """
    帯域パワーのサンプルデータ

    リアルタイムで受信したEEGデータの1サンプルを表す。
    """
    band_name: str          # 帯域名
    value: float            # パワー値
    timestamp: float        # タイムスタンプ（秒）


@dataclass
class ThresholdState:
    """
    動的閾値の状態

    音声フィードバック判定に使用される閾値情報を保持。
    """
    band_name: str              # 帯域名
    baseline: float             # ベースライン値（移動平均）
    current_threshold: float    # 現在の閾値
    current_value: float        # 現在の値
    is_good_state: bool         # 良好状態かどうか

    @property
    def deviation(self) -> float:
        """ベースラインからの偏差率"""
        if self.baseline == 0:
            return 0.0
        return (self.current_value - self.baseline) / self.baseline


@dataclass
class EEGChannel:
    """
    EEGチャネルの定義

    Museデバイスの各電極位置を表す。
    """
    name: str       # チャネル名 ("TP9", "AF7", "AF8", "TP10")
    color: str      # 表示色
    position: str   # 電極位置の説明 ("左耳後部", "左前頭部" 等)


@dataclass
class MovingAverageConfig:
    """
    移動平均設定

    データの平滑化に使用する移動平均の設定を保持。
    """
    enabled: bool = False
    window_seconds: float = 2.0     # 窓サイズ（秒）: 1.0〜4.0
    band_sample_rate: int = 10      # 帯域パワーのサンプルレート (Hz)
    eeg_sample_rate: int = 256      # EEG生データのサンプルレート (Hz)

    @property
    def band_window_size(self) -> int:
        """帯域パワー用の窓サイズ（サンプル数）"""
        return int(self.window_seconds * self.band_sample_rate)

    @property
    def eeg_window_size(self) -> int:
        """EEG生データ用の窓サイズ（サンプル数）"""
        return int(self.window_seconds * self.eeg_sample_rate)

    @classmethod
    def from_config(cls, config: dict) -> 'MovingAverageConfig':
        """設定辞書からインスタンスを生成"""
        if not config:
            return cls()

        # window_secondsを1.0〜4.0の範囲に制限
        window_seconds = config.get('window_seconds', 2.0)
        window_seconds = max(1.0, min(4.0, window_seconds))

        return cls(
            enabled=config.get('enabled', False),
            window_seconds=window_seconds,
            band_sample_rate=config.get('band_sample_rate', 10),
            eeg_sample_rate=config.get('eeg_sample_rate', 256)
        )


@dataclass
class LogConfig:
    """
    ログ設定

    CSVログの記録設定を保持。
    """
    enabled: bool = False
    output_directory: str = "logs"
    file_prefix: str = "eeg_session"
    interval_seconds: float = 1.0

    @classmethod
    def from_config(cls, config: dict) -> 'LogConfig':
        """設定辞書からインスタンスを生成"""
        if not config:
            return cls()

        return cls(
            enabled=config.get('enabled', False),
            output_directory=config.get('output_directory', 'logs'),
            file_prefix=config.get('file_prefix', 'eeg_session'),
            interval_seconds=config.get('interval_seconds', 1.0),
        )


@dataclass
class FocusScoreConfig:
    """
    Focus Score設定

    集中力評価指標の計算・表示に関する設定を保持。

    計算式: Focus Score = Log(Low Beta Power) / Log(Theta Power)
    """
    enabled: bool = True
    smoothing_factor: float = 0.3
    use_natural_log: bool = True

    # Low Beta帯域設定 (12-15 Hz)
    low_beta_freq_low: float = 12.0
    low_beta_freq_high: float = 15.0

    # Theta帯域設定 (4-8 Hz)
    theta_freq_low: float = 4.0
    theta_freq_high: float = 8.0

    # FFT設定
    fft_window_size: int = 256
    fft_sample_rate: int = 256

    # 表示設定
    display_color: str = "#00BFFF"
    min_value: float = 0.0
    max_value: float = 3.0

    @classmethod
    def from_config(cls, config: dict) -> 'FocusScoreConfig':
        """設定辞書からインスタンスを生成"""
        if not config:
            return cls()

        calc = config.get('calculation', {})
        low_beta = config.get('low_beta', {})
        theta = config.get('theta', {})
        fft = config.get('fft', {})
        display = config.get('display', {})

        return cls(
            enabled=config.get('enabled', True),
            smoothing_factor=calc.get('smoothing_factor', 0.3),
            use_natural_log=calc.get('use_natural_log', True),
            low_beta_freq_low=low_beta.get('freq_low', 12.0),
            low_beta_freq_high=low_beta.get('freq_high', 15.0),
            theta_freq_low=theta.get('freq_low', 4.0),
            theta_freq_high=theta.get('freq_high', 8.0),
            fft_window_size=fft.get('window_size', 256),
            fft_sample_rate=fft.get('sample_rate', 256),
            display_color=display.get('color', "#00BFFF"),
            min_value=display.get('min_value', 0.0),
            max_value=display.get('max_value', 3.0),
        )


@dataclass
class AppConfig:
    """
    アプリケーション設定

    settings.yamlから読み込まれる設定を保持。
    """
    # サーバー設定
    server_port: int = 5000
    server_host: str = "0.0.0.0"

    # UI設定
    ui_width: int = 1280
    ui_height: int = 360
    chroma_key_color: str = "#00FF00"
    update_interval_ms: int = 16

    # データ設定
    max_band_samples: int = 100
    max_eeg_points: int = 500

    # フィードバック設定
    feedback_enabled: bool = True
    threshold_window_size: int = 30
    threshold_sensitivity: float = 0.15
    good_state_sound: Optional[str] = None
    bad_state_sound: Optional[str] = None

    # Focus Score設定
    focus_score: Optional[FocusScoreConfig] = None

    # ログ設定
    log_config: Optional[LogConfig] = None

    # パワータイプ（絶対値/相対値）
    power_type: PowerType = PowerType.RELATIVE

    # 移動平均設定
    moving_average: Optional[MovingAverageConfig] = None

    @classmethod
    def from_config(cls, config: dict) -> 'AppConfig':
        """設定辞書からインスタンスを生成"""
        server = config.get('server', {})
        ui = config.get('ui', {})
        data = config.get('data', {})
        feedback = config.get('feedback', {})
        threshold = feedback.get('dynamic_threshold', {})
        audio = feedback.get('audio', {})
        focus_score_config = config.get('focus_score', {})
        logging_config = config.get('logging', {})

        # パワータイプ（デフォルト: relative）
        power_type_str = data.get('power_type', 'relative')
        power_type = PowerType(power_type_str)

        # 移動平均設定
        moving_average_config = data.get('moving_average', {})

        return cls(
            server_port=server.get('port', 5000),
            server_host=server.get('host', "0.0.0.0"),
            ui_width=ui.get('width', 1280),
            ui_height=ui.get('height', 360),
            chroma_key_color=ui.get('chroma_key_color', "#00FF00"),
            update_interval_ms=ui.get('update_interval_ms', 16),
            max_band_samples=data.get('max_band_samples', 100),
            max_eeg_points=data.get('max_eeg_points', 500),
            feedback_enabled=feedback.get('enabled', True),
            threshold_window_size=threshold.get('window_size', 30),
            threshold_sensitivity=threshold.get('sensitivity', 0.15),
            good_state_sound=audio.get('good_state_sound'),
            bad_state_sound=audio.get('bad_state_sound'),
            focus_score=FocusScoreConfig.from_config(focus_score_config),
            log_config=LogConfig.from_config(logging_config),
            power_type=power_type,
            moving_average=MovingAverageConfig.from_config(moving_average_config),
        )


# === センサーデータモデル ===

@dataclass
class MotionSample:
    """
    モーションセンサーのサンプルデータ（3軸）

    加速度センサーまたはジャイロスコープの1サンプルを表す。
    """
    x: float            # X軸
    y: float            # Y軸
    z: float            # Z軸
    timestamp: float    # タイムスタンプ（秒）


@dataclass
class SignalQuality:
    """
    信号品質の状態

    各EEGチャンネルの電極接触状態を保持。
    """
    tp9: bool = False   # True=良好, False=不良
    af7: bool = False
    af8: bool = False
    tp10: bool = False

    @property
    def all_good(self) -> bool:
        """全チャンネルが良好かどうか"""
        return all([self.tp9, self.af7, self.af8, self.tp10])

    @property
    def good_count(self) -> int:
        """良好なチャンネル数"""
        return sum([self.tp9, self.af7, self.af8, self.tp10])

    def as_list(self) -> List[bool]:
        """リスト形式で取得"""
        return [self.tp9, self.af7, self.af8, self.tp10]


@dataclass
class BatteryInfo:
    """
    バッテリー情報

    Museデバイスのバッテリー状態を保持。
    """
    charge_percent: float = 0.0     # 充電率 (%)
    fuel_gauge: float = 0.0         # 燃料ゲージ
    adc_voltage: float = 0.0        # ADC電圧
    temperature: float = 0.0        # 温度 (℃)


@dataclass
class EventState:
    """
    イベント検知状態

    瞬目/顎クレンチ/接触状態を保持。
    """
    blink: bool = False             # 瞬目検知
    jaw_clench: bool = False        # 顎クレンチ検知
    touching_forehead: bool = False # 額接触状態


@dataclass
class SensorConfig:
    """
    センサー設定

    追加センサーの有効/無効と設定を保持。
    """
    # モーションセンサー
    motion_enabled: bool = True
    accelerometer_enabled: bool = True
    gyroscope_enabled: bool = True
    max_motion_samples: int = 500

    # デバイス状態
    device_status_enabled: bool = True
    signal_quality_enabled: bool = True
    battery_enabled: bool = True
    touching_forehead_enabled: bool = True

    # イベント検知
    events_enabled: bool = True
    blink_enabled: bool = True
    jaw_clench_enabled: bool = True

    @classmethod
    def from_config(cls, config: dict) -> 'SensorConfig':
        """設定辞書からインスタンスを生成"""
        if not config:
            return cls()

        motion = config.get('motion', {})
        device_status = config.get('device_status', {})
        events = config.get('events', {})

        accelerometer = motion.get('accelerometer', {})
        gyroscope = motion.get('gyroscope', {})
        signal_quality = device_status.get('signal_quality', {})
        battery = device_status.get('battery', {})
        touching_forehead = device_status.get('touching_forehead', {})
        blink = events.get('blink', {})
        jaw_clench = events.get('jaw_clench', {})

        return cls(
            motion_enabled=motion.get('enabled', True),
            accelerometer_enabled=accelerometer.get('enabled', True),
            gyroscope_enabled=gyroscope.get('enabled', True),
            max_motion_samples=accelerometer.get('max_samples', 500),
            device_status_enabled=device_status.get('enabled', True),
            signal_quality_enabled=signal_quality.get('enabled', True),
            battery_enabled=battery.get('enabled', True),
            touching_forehead_enabled=touching_forehead.get('enabled', True),
            events_enabled=events.get('enabled', True),
            blink_enabled=blink.get('enabled', True),
            jaw_clench_enabled=jaw_clench.get('enabled', True),
        )
