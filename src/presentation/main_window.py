"""
OBSオーバーレイウィンドウ - メインUI

BandRegistryから動的にUIを構築し、
データバッファから取得したデータを表示する。
"""
from typing import Dict, Optional, TYPE_CHECKING

from PyQt5 import QtWidgets, QtCore
import pyqtgraph as pg

from ..domain.models import AppConfig
from ..domain.band_registry import BandRegistry
from ..application.data_buffer import EEGDataBuffer
from .widgets.outlined_label import OutlinedLabel
from .widgets.focus_score_widget import FocusScoreWidget
from .widgets.sensor_status_widget import SensorStatusWidget
from .graph_manager import BandGraphManager

if TYPE_CHECKING:
    from ..application.focus_score_service import FocusScoreService


class OBSOverlayWindow(QtWidgets.QMainWindow):
    """
    OBS用オーバーレイウィンドウ

    BandRegistryから動的にUI要素を生成し、
    リアルタイムでEEGデータを表示する。
    """

    def __init__(
        self,
        data_buffer: EEGDataBuffer,
        band_registry: BandRegistry,
        config: AppConfig,
        focus_score_service: Optional['FocusScoreService'] = None
    ):
        """
        Args:
            data_buffer: データバッファ
            band_registry: 周波数帯域レジストリ
            config: アプリケーション設定
            focus_score_service: Focus Scoreサービス（オプション）
        """
        super().__init__()
        self._data = data_buffer
        self._registry = band_registry
        self._config = config
        self._focus_service = focus_score_service
        self._labels: Dict[str, OutlinedLabel] = {}
        self._graph_manager: Optional[BandGraphManager] = None
        self._focus_widget: Optional[FocusScoreWidget] = None
        self._sensor_widget: Optional[SensorStatusWidget] = None

        self._setup_ui()
        self._setup_timer()

    def _setup_ui(self) -> None:
        """UI構築（レジストリベースで動的生成）"""
        # ウィンドウ設定
        self.setWindowTitle("EEG Overlay for OBS")
        self.setFixedSize(self._config.ui_width, self._config.ui_height)

        # 中央ウィジェット
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        central.setStyleSheet(f"background-color: {self._config.chroma_key_color};")

        # メイン縦レイアウト
        outer_layout = QtWidgets.QVBoxLayout(central)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.setSpacing(0)

        # === Focus Scoreウィジェット（上部） ===
        if self._focus_service is not None:
            focus_config = self._config.focus_score
            display_color = focus_config.display_color if focus_config else "#00BFFF"
            self._focus_widget = FocusScoreWidget(
                chroma_key_color=self._config.chroma_key_color,
                display_color=display_color
            )
            outer_layout.addWidget(self._focus_widget)

        # コンテンツ用ウィジェット（グラフ + ラベル）
        content_widget = QtWidgets.QWidget()
        content_widget.setStyleSheet(f"background-color: {self._config.chroma_key_color};")
        outer_layout.addWidget(content_widget, stretch=1)

        # メインレイアウト（左右分割）
        main_layout = QtWidgets.QHBoxLayout(content_widget)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(10)

        # === 左: バンドパワー時系列グラフ ===
        plot_widget = pg.PlotWidget()
        self._graph_manager = BandGraphManager(
            plot_widget,
            self._registry,
            self._config.chroma_key_color
        )
        main_layout.addWidget(plot_widget, stretch=3)

        # === 右: ラベルパネル ===
        label_panel = QtWidgets.QWidget()
        label_panel.setStyleSheet(f"background-color: {self._config.chroma_key_color};")
        label_layout = QtWidgets.QVBoxLayout(label_panel)
        label_layout.setContentsMargins(10, 10, 10, 10)
        label_layout.setSpacing(5)

        # レジストリから動的にラベルを生成
        label_layout.addStretch()
        for band in self._registry.get_all():
            label = OutlinedLabel(
                f"{band.display_name}\n---",
                band.color,
                self._config.chroma_key_color
            )
            self._labels[band.name] = label
            label_layout.addWidget(label)
            label_layout.addStretch()

        # === センサーステータスウィジェット ===
        sensor_config = self._data.sensor_config
        if sensor_config.device_status_enabled or sensor_config.events_enabled:
            self._sensor_widget = SensorStatusWidget(
                chroma_key_color=self._config.chroma_key_color
            )
            label_layout.addWidget(self._sensor_widget)

        main_layout.addWidget(label_panel, stretch=1)

    def _setup_timer(self) -> None:
        """更新タイマー設定"""
        self._timer = QtCore.QTimer()
        self._timer.timeout.connect(self._update_display)
        self._timer.start(self._config.update_interval_ms)

    def _update_display(self) -> None:
        """グラフとラベルを更新"""
        # 全帯域データを取得
        band_data = self._data.get_all_bands()

        # グラフ更新
        if self._graph_manager:
            self._graph_manager.update(band_data)

        # ラベル更新
        for band_name, data in band_data.items():
            if band_name in self._labels and len(data) > 0:
                band = self._registry.get(band_name)
                self._labels[band_name].setText(
                    f"{band.display_name}\n{data[-1]:.2f}"
                )

        # Focus Score更新
        if self._focus_service and self._focus_widget:
            result = self._focus_service.calculate_current()
            if result and result.is_valid:
                self._focus_widget.update_score(
                    result.score,
                    self._focus_service.get_history(),
                    result.trend
                )

        # センサーステータス更新
        if self._sensor_widget:
            self._sensor_widget.update_all(
                self._data.signal_quality,
                self._data.battery_info,
                self._data.event_state
            )

    def set_update_interval(self, interval_ms: int) -> None:
        """
        更新間隔を変更

        Args:
            interval_ms: 更新間隔（ミリ秒）
        """
        self._timer.setInterval(interval_ms)

    def pause_updates(self) -> None:
        """更新を一時停止"""
        self._timer.stop()

    def resume_updates(self) -> None:
        """更新を再開"""
        self._timer.start()

    @property
    def is_updating(self) -> bool:
        """更新中かどうか"""
        return self._timer.isActive()

    @property
    def graph_manager(self) -> Optional[BandGraphManager]:
        """グラフマネージャを取得"""
        return self._graph_manager

    @property
    def labels(self) -> Dict[str, OutlinedLabel]:
        """ラベル辞書を取得"""
        return self._labels
