"""
グラフマネージャ - 帯域パワーグラフの管理

BandRegistryと連携し、動的にグラフラインを生成する。
"""
from typing import Dict

import numpy as np
import pyqtgraph as pg

from ..domain.band_registry import BandRegistry


class BandGraphManager:
    """
    帯域パワーグラフの管理

    BandRegistryから動的にグラフラインを生成し、
    データ更新時にすべてのラインを更新する。
    """

    def __init__(
        self,
        plot_widget: pg.PlotWidget,
        band_registry: BandRegistry,
        chroma_key_color: str,
        line_width: int = 6
    ):
        """
        Args:
            plot_widget: PyQtGraphのプロットウィジェット
            band_registry: 周波数帯域レジストリ
            chroma_key_color: 背景色（クロマキー）
            line_width: ラインの太さ
        """
        self._plot = plot_widget
        self._registry = band_registry
        self._lines: Dict[str, pg.PlotDataItem] = {}
        self._line_width = line_width

        self._setup_plot(chroma_key_color)

    def _setup_plot(self, bg_color: str) -> None:
        """
        プロットを初期化

        Args:
            bg_color: 背景色
        """
        self._plot.setBackground(bg_color)
        self._plot.setYRange(0, 1.5, padding=0.05)
        self._plot.setXRange(0, 100, padding=0.02)
        self._plot.hideAxis("left")
        self._plot.hideAxis("bottom")

        # レジストリから動的にラインを作成
        for band in self._registry.get_all():
            self._lines[band.name] = self._plot.plot(
                [], [],
                pen=pg.mkPen(color=band.color, width=self._line_width)
            )

    def update(self, band_data: Dict[str, np.ndarray]) -> None:
        """
        全ラインを更新

        Args:
            band_data: {band_name: data} のマッピング
        """
        for band_name, data in band_data.items():
            if band_name in self._lines and len(data) > 0:
                self._lines[band_name].setData(range(len(data)), data)

    def update_band(self, band_name: str, data: np.ndarray) -> None:
        """
        特定の帯域ラインを更新

        Args:
            band_name: 帯域名
            data: データ配列
        """
        if band_name in self._lines and len(data) > 0:
            self._lines[band_name].setData(range(len(data)), data)

    def set_y_range(self, min_val: float, max_val: float) -> None:
        """
        Y軸の範囲を設定

        Args:
            min_val: 最小値
            max_val: 最大値
        """
        self._plot.setYRange(min_val, max_val)

    def set_x_range(self, min_val: float, max_val: float) -> None:
        """
        X軸の範囲を設定

        Args:
            min_val: 最小値
            max_val: 最大値
        """
        self._plot.setXRange(min_val, max_val)

    def clear(self) -> None:
        """全ラインをクリア"""
        for line in self._lines.values():
            line.setData([], [])

    @property
    def plot_widget(self) -> pg.PlotWidget:
        """プロットウィジェットを取得"""
        return self._plot

    @property
    def band_names(self) -> list:
        """登録されている帯域名のリスト"""
        return list(self._lines.keys())
