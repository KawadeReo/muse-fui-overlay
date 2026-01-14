"""
Focus Score表示ウィジェット - 集中力評価指標の視覚化

数値表示 + ミニトレンドグラフでFocus Scoreを表示する。
"""
from typing import List, Optional

from PyQt5 import QtWidgets, QtCore, QtGui
import pyqtgraph as pg
import numpy as np


class FocusScoreWidget(QtWidgets.QWidget):
    """
    Focus Score表示ウィジェット

    数値表示 + ミニトレンドグラフをコンパクトに配置。
    既存UIの上部にオーバーレイとして配置可能。
    """

    def __init__(
        self,
        chroma_key_color: str = "#00FF00",
        display_color: str = "#00BFFF",
        parent=None
    ):
        """
        Args:
            chroma_key_color: 背景のクロマキー色
            display_color: 表示色
            parent: 親ウィジェット
        """
        super().__init__(parent)
        self._chroma_key = chroma_key_color
        self._display_color = display_color
        self._score = 0.0
        self._history: List[float] = []
        self._trend = "stable"  # "up", "down", "stable"

        self._setup_ui()
        self.setFixedHeight(70)

    def _setup_ui(self) -> None:
        """UI構築"""
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(10, 5, 10, 5)
        layout.setSpacing(10)

        # === 左: スコアラベル（縁取り付き） ===
        self._label_widget = FocusScoreLabelWidget(
            self._chroma_key,
            self._display_color
        )
        self._label_widget.setFixedWidth(120)
        layout.addWidget(self._label_widget)

        # === 中: トレンドインジケータ ===
        self._trend_label = QtWidgets.QLabel("")
        self._trend_label.setFixedWidth(30)
        self._trend_label.setAlignment(QtCore.Qt.AlignCenter)
        self._trend_label.setStyleSheet(f"""
            QLabel {{
                color: {self._display_color};
                font-size: 24px;
                font-weight: bold;
                background-color: {self._chroma_key};
            }}
        """)
        layout.addWidget(self._trend_label)

        # === 右: ミニトレンドグラフ ===
        self._mini_graph = pg.PlotWidget()
        self._mini_graph.setBackground(self._chroma_key)
        self._mini_graph.setFixedSize(180, 60)
        self._mini_graph.hideAxis("left")
        self._mini_graph.hideAxis("bottom")
        self._mini_graph.setYRange(0, 3)
        self._mini_graph.setXRange(0, 50)
        self._mini_graph.setMouseEnabled(x=False, y=False)

        # トレンドライン
        self._trend_line = self._mini_graph.plot(
            [], [],
            pen=pg.mkPen(color=self._display_color, width=2)
        )

        # 基準線（1.0）
        self._baseline = self._mini_graph.addLine(
            y=1.0,
            pen=pg.mkPen(color="#FFFFFF", width=1, style=QtCore.Qt.DashLine)
        )

        layout.addWidget(self._mini_graph)
        layout.addStretch()

        self.setStyleSheet(f"background-color: {self._chroma_key};")

    def update_score(
        self,
        score: float,
        history: List[float],
        trend: str = "stable"
    ) -> None:
        """
        スコアと履歴を更新

        Args:
            score: 現在のFocus Score
            history: スコア履歴
            trend: トレンド ("up", "down", "stable")
        """
        self._score = score
        self._history = history[-50:]  # 直近50サンプル
        self._trend = trend

        # ラベル更新
        self._label_widget.set_score(score)

        # トレンドインジケータ更新
        trend_symbols = {
            "up": "\u2191",     # 上矢印
            "down": "\u2193",   # 下矢印
            "stable": "-"
        }
        self._trend_label.setText(trend_symbols.get(trend, "-"))

        # トレンドインジケータの色
        trend_colors = {
            "up": "#00FF00",    # 緑（良好）
            "down": "#FF4444",  # 赤（低下）
            "stable": self._display_color
        }
        color = trend_colors.get(trend, self._display_color)
        self._trend_label.setStyleSheet(f"""
            QLabel {{
                color: {color};
                font-size: 24px;
                font-weight: bold;
                background-color: {self._chroma_key};
            }}
        """)

        # グラフ更新
        if self._history:
            self._trend_line.setData(
                range(len(self._history)),
                self._history
            )

    def set_display_color(self, color: str) -> None:
        """
        表示色を変更

        Args:
            color: 新しい表示色
        """
        self._display_color = color
        self._label_widget.set_color(color)
        self._trend_line.setPen(pg.mkPen(color=color, width=2))

    @property
    def score(self) -> float:
        """現在のスコア"""
        return self._score


class FocusScoreLabelWidget(QtWidgets.QWidget):
    """
    Focus Scoreのラベル表示（縁取り付き）

    クロマキー背景で視認性を確保するための縁取り付きテキスト表示。
    """

    def __init__(
        self,
        chroma_key_color: str = "#00FF00",
        display_color: str = "#00BFFF",
        parent=None
    ):
        super().__init__(parent)
        self._score = 0.0
        self._chroma_key_color = chroma_key_color
        self._color = QtGui.QColor(display_color)
        self._outline_color = QtGui.QColor("#000000")
        self._outline_width = 2

        # フォント設定
        self._title_font = QtGui.QFont("Arial", 12, QtGui.QFont.Bold)
        self._score_font = QtGui.QFont("Arial", 24, QtGui.QFont.Bold)

    def set_score(self, score: float) -> None:
        """スコアを更新"""
        self._score = score
        self.update()

    def set_color(self, color: str) -> None:
        """表示色を変更"""
        self._color = QtGui.QColor(color)
        self.update()

    def paintEvent(self, event):
        """カスタム描画"""
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)

        # 背景をクロマキー色で塗る
        painter.fillRect(self.rect(), QtGui.QColor(self._chroma_key_color))

        rect = self.rect()

        # タイトル「Focus」を描画
        self._draw_outlined_text(
            painter,
            "Focus",
            self._title_font,
            rect.x() + rect.width() // 2,
            rect.y() + 18
        )

        # スコア値を描画
        score_text = f"{self._score:.2f}"
        self._draw_outlined_text(
            painter,
            score_text,
            self._score_font,
            rect.x() + rect.width() // 2,
            rect.y() + 50
        )

    def _draw_outlined_text(
        self,
        painter: QtGui.QPainter,
        text: str,
        font: QtGui.QFont,
        center_x: int,
        center_y: int
    ) -> None:
        """縁取り付きテキストを描画"""
        painter.setFont(font)

        path = QtGui.QPainterPath()
        path.addText(0, 0, font, text)

        # テキストを中央揃え
        bounds = path.boundingRect()
        x = center_x - bounds.width() / 2 - bounds.x()
        y = center_y - bounds.height() / 2 - bounds.y()

        painter.save()
        painter.translate(x, y)

        # 縁取り
        pen = QtGui.QPen(self._outline_color)
        pen.setWidth(self._outline_width)
        painter.strokePath(path, pen)

        # 塗りつぶし
        painter.fillPath(path, self._color)

        painter.restore()
