"""
設定ローダー - YAML設定ファイルの読み込みと変換
"""
import yaml
from pathlib import Path
from typing import Optional

from ..domain.models import AppConfig, FrequencyBand, PowerType, SensorConfig
from ..domain.band_registry import BandRegistry


class ConfigLoader:
    """
    YAML設定ファイルの読み込みと変換

    設定ファイルからアプリケーション設定とBandRegistryを構築する。
    """

    def __init__(self, config_path: Optional[Path] = None):
        """
        Args:
            config_path: 設定ファイルのパス（Noneの場合はデフォルトパスを使用）
        """
        if config_path is None:
            # デフォルトは config/settings.yaml
            config_path = Path(__file__).parent.parent.parent / "config" / "settings.yaml"
        self._config_path = config_path
        self._raw_config: Optional[dict] = None

    def load(self) -> dict:
        """
        設定ファイルを読み込み

        Returns:
            dict: 設定辞書

        Raises:
            FileNotFoundError: 設定ファイルが見つからない場合
        """
        if self._raw_config is None:
            if not self._config_path.exists():
                raise FileNotFoundError(f"Config file not found: {self._config_path}")

            with open(self._config_path, 'r', encoding='utf-8') as f:
                self._raw_config = yaml.safe_load(f)

        return self._raw_config

    def get_app_config(self) -> AppConfig:
        """
        アプリケーション設定を取得

        Returns:
            AppConfig: アプリケーション設定
        """
        raw = self.load()
        return AppConfig.from_config(raw)

    def create_band_registry(self) -> BandRegistry:
        """
        設定からBandRegistryを構築

        Returns:
            BandRegistry: 構築されたレジストリ
        """
        raw = self.load()
        registry = BandRegistry()

        # パワータイプを取得（デフォルト: relative）
        data_config = raw.get('data', {})
        power_type_str = data_config.get('power_type', 'relative')
        power_type = PowerType(power_type_str)

        for band_config in raw.get('frequency_bands', []):
            registry.register_from_config(band_config, power_type)

        return registry

    def get_eeg_channels(self) -> dict:
        """
        EEGチャネル設定を取得

        Returns:
            dict: チャネル設定 {チャネル名: {color: ...}}
        """
        raw = self.load()
        return raw.get('channels', {})

    def get_sensor_config(self) -> SensorConfig:
        """
        センサー設定を取得

        Returns:
            SensorConfig: センサー設定
        """
        raw = self.load()
        sensors = raw.get('sensors', {})
        return SensorConfig.from_config(sensors)

    @staticmethod
    def get_default_config() -> dict:
        """
        デフォルト設定を取得

        設定ファイルが存在しない場合に使用するデフォルト値。

        Returns:
            dict: デフォルト設定
        """
        return {
            'server': {
                'port': 5000,
                'host': '0.0.0.0'
            },
            'ui': {
                'width': 1280,
                'height': 360,
                'chroma_key_color': '#00FF00',
                'update_interval_ms': 16
            },
            'data': {
                'max_band_samples': 100,
                'max_eeg_points': 500
            },
            'frequency_bands': [
                {
                    'name': 'theta',
                    'display_name': 'Theta',
                    'color': '#9B59B6',
                    'osc_path': '/muse/elements/theta_absolute',
                    'target_direction': 'decrease',
                    'frequency_range': [4, 8]
                },
                {
                    'name': 'alpha',
                    'display_name': 'Alpha',
                    'color': '#FFFFFF',
                    'osc_path': '/muse/elements/alpha_absolute',
                    'target_direction': 'balance',
                    'frequency_range': [8, 12]
                },
                {
                    'name': 'beta',
                    'display_name': 'Beta',
                    'color': '#F1C40F',
                    'osc_path': '/muse/elements/beta_absolute',
                    'target_direction': 'increase',
                    'frequency_range': [12, 30]
                }
            ],
            'feedback': {
                'enabled': True,
                'dynamic_threshold': {
                    'window_size': 30,
                    'sensitivity': 0.15
                },
                'audio': {
                    'good_state_sound': None,
                    'bad_state_sound': None
                }
            },
            'channels': {
                'TP9': {'color': '#FF6B6B'},
                'AF7': {'color': '#4ECDC4'},
                'AF8': {'color': '#45B7D1'},
                'TP10': {'color': '#96CEB4'}
            }
        }


def load_config(config_path: Optional[Path] = None) -> tuple[AppConfig, BandRegistry]:
    """
    設定をロードするユーティリティ関数

    Args:
        config_path: 設定ファイルのパス

    Returns:
        tuple[AppConfig, BandRegistry]: 設定とレジストリのタプル
    """
    loader = ConfigLoader(config_path)

    try:
        app_config = loader.get_app_config()
        band_registry = loader.create_band_registry()
    except FileNotFoundError:
        # 設定ファイルが見つからない場合はデフォルト設定を使用
        default = ConfigLoader.get_default_config()
        loader._raw_config = default
        app_config = loader.get_app_config()
        band_registry = loader.create_band_registry()

    return app_config, band_registry
