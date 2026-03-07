"""
OpenMuse - Mind Monitor OSC Receiver
OSCデータの受信とGUIによるリアルタイム脳波可視化
"""
import sys

import pyqtgraph as pg
from PyQt5.QtWidgets import QApplication

# PyQtGraph設定
pg.setConfigOptions(antialias=False)
pg.setConfigOption('background', 'k')
pg.setConfigOption('foreground', 'w')


def main():
    from .main_window import MainWindow
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
