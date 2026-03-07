"""
脳波ログ解析ツール
CSVログファイルを読み込み、各帯域のパワー値を高い順にソートしてグラフ表示
"""
import sys
import csv
import re
from datetime import datetime
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional

import numpy as np
import pyqtgraph as pg
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QGroupBox, QScrollArea
)
from PyQt5.QtGui import QColor

# PyQtGraph設定
pg.setConfigOptions(antialias=False)
pg.setConfigOption('background', 'k')
pg.setConfigOption('foreground', 'w')


# 帯域定義
BAND_NAMES = ['delta', 'theta', 'alpha', 'beta', 'gamma']
BAND_COLORS = {
    'delta': '#9B59B6',  # 紫
    'theta': '#3498DB',  # 青
    'alpha': '#2ECC71',  # 緑
    'beta': '#E67E22',   # オレンジ
    'gamma': '#E74C3C'   # 赤
}
BAND_LABELS = {
    'delta': 'Delta (1-4Hz)',
    'theta': 'Theta (4-8Hz)',
    'alpha': 'Alpha (8-13Hz)',
    'beta': 'Beta (13-30Hz)',
    'gamma': 'Gamma (30-100Hz)'
}


@dataclass
class BandPowerSample:
    """1サンプルの帯域パワーデータ"""
    timestamp: datetime
    band_name: str
    avg_value: float
    channel_values: List[float]


class OscLogParser:
    """OSCログCSVファイルのパーサー"""

    BAND_NAMES = {'delta', 'theta', 'alpha', 'beta', 'gamma'}

    def parse_file(self, file_path: str) -> List[BandPowerSample]:
        """CSVファイルを読み込み、帯域パワーデータを抽出"""
        samples = []

        with open(file_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)

            for row in reader:
                data_type = row['data_type']

                # 帯域パワーデータのみ抽出
                if data_type not in self.BAND_NAMES:
                    continue

                try:
                    timestamp = datetime.strptime(
                        row['timestamp'],
                        '%Y-%m-%d %H:%M:%S.%f'
                    )
                except ValueError:
                    continue

                avg, channels = self._parse_values_string(row['values'])

                samples.append(BandPowerSample(
                    timestamp=timestamp,
                    band_name=data_type,
                    avg_value=avg,
                    channel_values=channels
                ))

        return samples

    def _parse_values_string(self, values_str: str) -> Tuple[float, List[float]]:
        """
        'avg=-0.4429 (values=['1.1996', '-0.1461', '-4.0568', '1.2318'])'
        をパースして (avg, [ch1, ch2, ch3, ch4]) を返す

        OSC値は対数スケール(log10)なので、10^x で実数に変換
        """
        # avg値の抽出（対数スケール）
        avg_match = re.search(r'avg=([-\d.]+)', values_str)
        avg_log = float(avg_match.group(1)) if avg_match else 0.0
        # 実数に変換: 10^x
        avg = 10 ** avg_log

        # 4チャネル値の抽出（対数スケール）
        values_match = re.search(r"values=\[(.*?)\]", values_str)
        if values_match:
            inner = values_match.group(1)
            channel_values = [
                10 ** float(v.strip("' "))
                for v in inner.split(',')
            ]
        else:
            channel_values = [1.0] * 4

        return avg, channel_values


class BandDataProcessor:
    """帯域パワーデータの処理・集計"""

    def __init__(self, samples: List[BandPowerSample]):
        self._samples = samples
        self._band_data: Dict[str, List[Tuple[datetime, float]]] = {
            band: [] for band in BAND_NAMES
        }
        self._process_samples()

    def _process_samples(self):
        """サンプルを帯域ごとに分類"""
        for sample in self._samples:
            self._band_data[sample.band_name].append(
                (sample.timestamp, sample.avg_value)
            )

    def get_sorted_values(self, band_name: str, descending: bool = True) -> np.ndarray:
        """
        指定帯域のパワー値を高い順（または低い順）にソートして返す

        Returns:
            ソート済みのパワー値配列
        """
        if not self._band_data[band_name]:
            return np.array([])

        values = np.array([v for _, v in self._band_data[band_name]])
        sorted_values = np.sort(values)

        if descending:
            sorted_values = sorted_values[::-1]

        return sorted_values

    def get_sample_count(self, band_name: str) -> int:
        """指定帯域のサンプル数を取得"""
        return len(self._band_data[band_name])

    def get_total_samples(self) -> int:
        """総サンプル数を取得"""
        return len(self._samples)


class SortedBandChartWidget(QWidget):
    """1つの帯域のソート済みグラフウィジェット"""

    def __init__(self, band_name: str, parent=None):
        super().__init__(parent)
        self._band_name = band_name
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)

        # タイトルラベル
        title = QLabel(f'{BAND_LABELS[self._band_name]}')
        title.setStyleSheet(f'color: {BAND_COLORS[self._band_name]}; font-weight: bold; font-size: 14px;')
        layout.addWidget(title)

        # グラフウィジェット
        self._plot_widget = pg.PlotWidget()
        self._plot_widget.setLabel('bottom', 'インデックス（高い順）')
        self._plot_widget.setLabel('left', 'パワー値（実数）')
        self._plot_widget.showGrid(x=True, y=True, alpha=0.3)
        self._plot_widget.setMinimumHeight(200)

        layout.addWidget(self._plot_widget)

    def set_data(self, sorted_values: np.ndarray):
        """ソート済みデータを設定してグラフ更新"""
        self._plot_widget.clear()

        if len(sorted_values) == 0:
            return

        # X軸: インデックス（0, 1, 2, ...）
        x = np.arange(len(sorted_values))

        # 折れ線グラフを描画
        color = QColor(BAND_COLORS[self._band_name])
        pen = pg.mkPen(color, width=2)
        self._plot_widget.plot(x, sorted_values, pen=pen)

        # 塗りつぶし
        fill = pg.FillBetweenItem(
            pg.PlotDataItem(x, sorted_values),
            pg.PlotDataItem(x, np.zeros_like(sorted_values)),
            brush=pg.mkBrush(color.red(), color.green(), color.blue(), 50)
        )
        self._plot_widget.addItem(fill)


class LogAnalyzerWindow(QMainWindow):
    """ログ解析メインウィンドウ"""

    def __init__(self):
        super().__init__()
        self._parser = OscLogParser()
        self._processor: Optional[BandDataProcessor] = None
        self._current_file: Optional[str] = None
        self._band_charts: Dict[str, SortedBandChartWidget] = {}
        self._init_ui()

    def _init_ui(self):
        """UI初期化"""
        self.setWindowTitle('脳波ログ解析ツール - 帯域別ソート表示')
        self.setMinimumSize(1000, 900)

        # 中央ウィジェット
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        main_layout = QVBoxLayout(central_widget)

        # ツールバー
        toolbar_layout = QHBoxLayout()

        self._open_button = QPushButton('ファイルを開く')
        self._open_button.clicked.connect(self._on_open_file)
        toolbar_layout.addWidget(self._open_button)

        self._save_button = QPushButton('画像保存')
        self._save_button.clicked.connect(self._on_export_image)
        self._save_button.setEnabled(False)
        toolbar_layout.addWidget(self._save_button)

        toolbar_layout.addStretch()

        self._file_label = QLabel('ファイル未選択')
        toolbar_layout.addWidget(self._file_label)

        main_layout.addLayout(toolbar_layout)

        # スクロールエリア
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_widget = QWidget()
        self._charts_layout = QVBoxLayout(scroll_widget)

        # 各帯域のグラフを作成
        for band in BAND_NAMES:
            group = QGroupBox(f'{BAND_LABELS[band]} - パワー値（高い順）')
            group_layout = QVBoxLayout(group)

            chart = SortedBandChartWidget(band)
            self._band_charts[band] = chart
            group_layout.addWidget(chart)

            self._charts_layout.addWidget(group)

        scroll_area.setWidget(scroll_widget)
        main_layout.addWidget(scroll_area)

        # ステータスバー
        self._status_label = QLabel('準備完了')
        main_layout.addWidget(self._status_label)

    def _on_open_file(self):
        """ファイル選択ダイアログ"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, 'CSVファイルを選択', '', 'CSV Files (*.csv);;All Files (*)'
        )
        if file_path:
            self._load_file(file_path)

    def _load_file(self, file_path: str):
        """ファイル読み込みと表示更新"""
        try:
            self._status_label.setText('読み込み中...')
            QApplication.processEvents()

            samples = self._parser.parse_file(file_path)

            if not samples:
                self._status_label.setText('エラー: 有効なデータがありません')
                return

            self._processor = BandDataProcessor(samples)
            self._current_file = file_path

            # ファイル名表示
            file_name = file_path.split('/')[-1].split('\\')[-1]
            self._file_label.setText(f'ファイル: {file_name}')

            # グラフ更新
            self._update_charts()

            # ボタン有効化
            self._save_button.setEnabled(True)

            # ステータス更新
            total = self._processor.get_total_samples()
            self._status_label.setText(f'読み込み完了: {total} サンプル')

        except Exception as e:
            self._status_label.setText(f'エラー: {str(e)}')

    def _update_charts(self):
        """グラフを更新"""
        if not self._processor:
            return

        for band in BAND_NAMES:
            sorted_values = self._processor.get_sorted_values(band, descending=True)
            self._band_charts[band].set_data(sorted_values)

    def _on_export_image(self):
        """画像として保存"""
        if not self._current_file:
            return

        # デフォルトファイル名
        default_name = self._current_file.replace('.csv', '_sorted.png')

        file_path, _ = QFileDialog.getSaveFileName(
            self, '画像を保存', default_name,
            'PNG Files (*.png);;All Files (*)'
        )

        if file_path:
            try:
                # ウィンドウ全体をキャプチャ
                pixmap = self.grab()
                pixmap.save(file_path)
                self._status_label.setText(f'画像を保存しました: {file_path}')
            except Exception as e:
                self._status_label.setText(f'保存エラー: {str(e)}')


def main():
    app = QApplication(sys.argv)

    # アプリケーションスタイル
    app.setStyle('Fusion')

    window = LogAnalyzerWindow()
    window.show()

    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
