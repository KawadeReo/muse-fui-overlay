"""
OutlinedLabel - 縁取り付きラベルウィジェット

クロマキー背景で視認性を確保するための縁取り付きテキスト表示。
"""
from PyQt5 import QtWidgets, QtCore, QtGui


class OutlinedLabel(QtWidgets.QWidget):
    """
    縁取り付きラベル（クロマキー対応）

    緑のクロマキー背景上で見やすいように、
    テキストに黒い縁取りを付けて表示する。
    """

    def __init__(
        self,
        text: str = "",
        color: str = "#FFFFFF",
        chroma_key_color: str = "#00FF00",
        parent=None
    ):
        """
        Args:
            text: 表示テキスト
            color: テキスト色
            chroma_key_color: 背景のクロマキー色
            parent: 親ウィジェット
        """
        super().__init__(parent)
        self._text = text
        self._color = QtGui.QColor(color)
        self._chroma_key_color = chroma_key_color
        self._outline_color = QtGui.QColor("#000000")
        self._outline_width = 3
        self._font = QtGui.QFont("Arial", 28, QtGui.QFont.Bold)
        self.setMinimumHeight(80)

    def setText(self, text: str) -> None:
        """
        テキストを更新

        Args:
            text: 新しいテキスト
        """
        self._text = text
        self.update()

    def setColor(self, color: str) -> None:
        """
        テキスト色を変更

        Args:
            color: 新しい色（16進数カラーコード）
        """
        self._color = QtGui.QColor(color)
        self.update()

    def setFont(self, font: QtGui.QFont) -> None:
        """
        フォントを変更

        Args:
            font: 新しいフォント
        """
        self._font = font
        self.update()

    def setOutlineWidth(self, width: int) -> None:
        """
        縁取りの太さを変更

        Args:
            width: 縁取りの太さ（ピクセル）
        """
        self._outline_width = width
        self.update()

    def setOutlineColor(self, color: str) -> None:
        """
        縁取りの色を変更

        Args:
            color: 縁取り色（16進数カラーコード）
        """
        self._outline_color = QtGui.QColor(color)
        self.update()

    def paintEvent(self, event):
        """カスタム描画"""
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.setFont(self._font)

        # 背景をクロマキー色で塗る
        painter.fillRect(self.rect(), QtGui.QColor(self._chroma_key_color))

        # テキストの描画位置を計算
        rect = self.rect()

        # 縁取り（黒）を描画
        pen = QtGui.QPen(self._outline_color)
        pen.setWidth(self._outline_width)
        painter.setPen(pen)

        path = QtGui.QPainterPath()
        path.addText(0, 0, self._font, self._text)

        # テキストを中央に配置
        bounds = path.boundingRect()
        x = (rect.width() - bounds.width()) / 2 - bounds.x()
        y = (rect.height() - bounds.height()) / 2 - bounds.y()

        painter.translate(x, y)
        painter.strokePath(path, pen)
        painter.fillPath(path, self._color)

    @property
    def text(self) -> str:
        """現在のテキスト"""
        return self._text

    @property
    def color(self) -> QtGui.QColor:
        """現在のテキスト色"""
        return self._color
