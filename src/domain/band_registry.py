"""
帯域レジストリ - 周波数帯域の一元管理

拡張性の核となるコンポーネント。
設定ファイルに帯域を追加するだけで、システム全体に自動反映される。
"""
from typing import Dict, List, Optional
from .models import FrequencyBand, PowerType


class BandRegistry:
    """
    周波数帯域レジストリ

    全ての周波数帯域情報を一元管理し、
    他のモジュールはここから動的に情報を取得する。
    """

    def __init__(self):
        self._bands: Dict[str, FrequencyBand] = {}

    def register(self, band: FrequencyBand) -> None:
        """
        帯域を登録

        Args:
            band: 登録する周波数帯域
        """
        self._bands[band.name] = band

    def register_from_config(
        self,
        config: dict,
        power_type: PowerType = PowerType.RELATIVE
    ) -> None:
        """
        設定辞書から帯域を登録

        Args:
            config: 帯域設定の辞書
            power_type: パワータイプ（osc_path自動生成に使用）
        """
        band = FrequencyBand.from_config(config, power_type)
        self.register(band)

    def get(self, name: str) -> FrequencyBand:
        """
        帯域を取得

        Args:
            name: 帯域名

        Returns:
            FrequencyBand: 指定された帯域

        Raises:
            KeyError: 帯域が見つからない場合
        """
        if name not in self._bands:
            raise KeyError(f"Unknown band: {name}")
        return self._bands[name]

    def get_optional(self, name: str) -> Optional[FrequencyBand]:
        """
        帯域を取得（存在しない場合はNone）

        Args:
            name: 帯域名

        Returns:
            Optional[FrequencyBand]: 指定された帯域、または None
        """
        return self._bands.get(name)

    def get_all(self) -> List[FrequencyBand]:
        """
        全帯域を取得

        Returns:
            List[FrequencyBand]: 登録されている全ての帯域
        """
        return list(self._bands.values())

    def get_names(self) -> List[str]:
        """
        全帯域名を取得

        Returns:
            List[str]: 登録されている全ての帯域名
        """
        return list(self._bands.keys())

    def get_osc_path_mapping(self) -> Dict[str, str]:
        """
        OSCパスと帯域名のマッピングを取得

        Returns:
            Dict[str, str]: {osc_path: band_name} のマッピング
        """
        return {band.osc_path: band.name for band in self._bands.values()}

    def get_by_osc_path(self, osc_path: str) -> Optional[FrequencyBand]:
        """
        OSCパスから帯域を取得

        Args:
            osc_path: OSCアドレス

        Returns:
            Optional[FrequencyBand]: 対応する帯域、または None
        """
        for band in self._bands.values():
            if band.osc_path == osc_path:
                return band
        return None

    def __len__(self) -> int:
        """登録されている帯域数"""
        return len(self._bands)

    def __contains__(self, name: str) -> bool:
        """帯域が登録されているか確認"""
        return name in self._bands

    def __iter__(self):
        """帯域をイテレート"""
        return iter(self._bands.values())
