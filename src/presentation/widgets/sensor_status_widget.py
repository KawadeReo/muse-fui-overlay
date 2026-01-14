"""
センサーステータスウィジェット - 信号品質・バッテリー・イベント表示

Museデバイスのセンサー状態をリアルタイム表示する。
"""
from typing import Optional

from PyQt5 import QtWidgets, QtCore, QtGui

from ...domain.models import SignalQuality, BatteryInfo, EventState


class SensorStatusWidget(QtWidgets.QWidget):
    """
    センサーステータス表示ウィジェット

    信号品質インジケーター、バッテリー残量、イベント状態を表示。
    """

    def __init__(
        self,
        chroma_key_color: str = "#00FF00",
        parent: Optional[QtWidgets.QWidget] = None
    ):
        """
        Args:
            chroma_key_color: 背景色（クロマキー用）
            parent: 親ウィジェット
        """
        super().__init__(parent)
        self._chroma_color = chroma_key_color
        self._signal_quality: SignalQuality = SignalQuality()
        self._battery_info: BatteryInfo = BatteryInfo()
        self._event_state: EventState = EventState()

        # イベント表示用のタイマー（点滅表示）
        self._blink_flash = False
        self._jaw_flash = False

        self._setup_ui()

    def _setup_ui(self) -> None:
        """UI構築"""
        self.setStyleSheet(f"background-color: {self._chroma_color};")
        self.setFixedHeight(80)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(3)

        # === 信号品質セクション ===
        signal_layout = QtWidgets.QHBoxLayout()
        signal_layout.setSpacing(5)

        signal_label = QtWidgets.QLabel("Signal:")
        signal_label.setStyleSheet("color: white; font-size: 11px; font-weight: bold;")
        signal_layout.addWidget(signal_label)

        # 各チャンネルのインジケーター
        self._signal_indicators = {}
        for channel in ["TP9", "AF7", "AF8", "TP10"]:
            indicator = QtWidgets.QLabel("●")
            indicator.setStyleSheet("color: gray; font-size: 14px;")
            indicator.setToolTip(channel)
            self._signal_indicators[channel] = indicator
            signal_layout.addWidget(indicator)

        signal_layout.addStretch()
        layout.addLayout(signal_layout)

        # === バッテリーセクション ===
        battery_layout = QtWidgets.QHBoxLayout()
        battery_layout.setSpacing(5)

        battery_label = QtWidgets.QLabel("Battery:")
        battery_label.setStyleSheet("color: white; font-size: 11px; font-weight: bold;")
        battery_layout.addWidget(battery_label)

        self._battery_value = QtWidgets.QLabel("---%")
        self._battery_value.setStyleSheet("color: #00BFFF; font-size: 12px;")
        battery_layout.addWidget(self._battery_value)

        self._battery_temp = QtWidgets.QLabel("")
        self._battery_temp.setStyleSheet("color: #888888; font-size: 10px;")
        battery_layout.addWidget(self._battery_temp)

        battery_layout.addStretch()
        layout.addLayout(battery_layout)

        # === イベントセクション ===
        event_layout = QtWidgets.QHBoxLayout()
        event_layout.setSpacing(8)

        self._blink_indicator = QtWidgets.QLabel("👁")
        self._blink_indicator.setStyleSheet("font-size: 14px; opacity: 0.3;")
        self._blink_indicator.setToolTip("Blink Detection")
        event_layout.addWidget(self._blink_indicator)

        self._jaw_indicator = QtWidgets.QLabel("😬")
        self._jaw_indicator.setStyleSheet("font-size: 14px; opacity: 0.3;")
        self._jaw_indicator.setToolTip("Jaw Clench Detection")
        event_layout.addWidget(self._jaw_indicator)

        self._touch_indicator = QtWidgets.QLabel("✋")
        self._touch_indicator.setStyleSheet("font-size: 14px; opacity: 0.3;")
        self._touch_indicator.setToolTip("Touching Forehead")
        event_layout.addWidget(self._touch_indicator)

        event_layout.addStretch()
        layout.addLayout(event_layout)

    def update_signal_quality(self, quality: SignalQuality) -> None:
        """
        信号品質を更新

        Args:
            quality: 信号品質データ
        """
        self._signal_quality = quality

        # 各チャンネルのインジケーター更新
        channel_states = {
            "TP9": quality.tp9,
            "AF7": quality.af7,
            "AF8": quality.af8,
            "TP10": quality.tp10
        }

        for channel, is_good in channel_states.items():
            if channel in self._signal_indicators:
                if is_good:
                    self._signal_indicators[channel].setStyleSheet(
                        "color: #00FF00; font-size: 14px;"  # 緑=良好
                    )
                else:
                    self._signal_indicators[channel].setStyleSheet(
                        "color: #FF4444; font-size: 14px;"  # 赤=不良
                    )

    def update_battery(self, info: BatteryInfo) -> None:
        """
        バッテリー情報を更新

        Args:
            info: バッテリー情報
        """
        self._battery_info = info

        # バッテリー残量
        if info.charge_percent > 0:
            self._battery_value.setText(f"{info.charge_percent:.0f}%")

            # 残量に応じて色を変更
            if info.charge_percent > 50:
                color = "#00FF00"  # 緑
            elif info.charge_percent > 20:
                color = "#FFAA00"  # オレンジ
            else:
                color = "#FF4444"  # 赤
            self._battery_value.setStyleSheet(f"color: {color}; font-size: 12px;")

        # 温度
        if info.temperature > 0:
            self._battery_temp.setText(f"({info.temperature:.0f}°C)")

    def update_events(self, state: EventState) -> None:
        """
        イベント状態を更新

        Args:
            state: イベント状態
        """
        self._event_state = state

        # 瞬目
        if state.blink:
            self._blink_indicator.setStyleSheet("font-size: 14px;")
            self._blink_flash = True
        else:
            self._blink_indicator.setStyleSheet("font-size: 14px; opacity: 0.3;")

        # 顎クレンチ
        if state.jaw_clench:
            self._jaw_indicator.setStyleSheet("font-size: 14px;")
            self._jaw_flash = True
        else:
            self._jaw_indicator.setStyleSheet("font-size: 14px; opacity: 0.3;")

        # 接触
        if state.touching_forehead:
            self._touch_indicator.setStyleSheet("font-size: 14px;")
        else:
            self._touch_indicator.setStyleSheet("font-size: 14px; opacity: 0.3;")

    def update_all(
        self,
        signal_quality: SignalQuality,
        battery_info: BatteryInfo,
        event_state: EventState
    ) -> None:
        """
        全センサー状態を一括更新

        Args:
            signal_quality: 信号品質
            battery_info: バッテリー情報
            event_state: イベント状態
        """
        self.update_signal_quality(signal_quality)
        self.update_battery(battery_info)
        self.update_events(event_state)
