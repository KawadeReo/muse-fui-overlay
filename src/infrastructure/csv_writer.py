"""
CSVログライター - スレッドセーフなCSVファイル書き込み

ログファイルの作成、ヘッダー書き込み、データ追記を担当。
"""
import csv
import threading
from datetime import datetime
from pathlib import Path
from typing import List, Optional, TextIO


class CSVLogWriter:
    """
    スレッドセーフなCSVログライター

    ファイルI/Oをカプセル化し、
    バッファリングと安全な書き込みを提供。
    """

    def __init__(
        self,
        output_directory: str,
        file_prefix: str,
        headers: List[str]
    ):
        """
        Args:
            output_directory: 出力ディレクトリパス
            file_prefix: ファイル名プレフィックス
            headers: CSVヘッダー列
        """
        self._output_dir = Path(output_directory)
        self._file_prefix = file_prefix
        self._headers = headers
        self._lock = threading.Lock()
        self._file: Optional[TextIO] = None
        self._writer: Optional[csv.writer] = None
        self._session_id: Optional[str] = None
        self._file_path: Optional[Path] = None

    def start_session(self) -> str:
        """
        新しいログセッションを開始

        Returns:
            str: セッションID
        """
        with self._lock:
            # 既存セッションがあればクローズ
            if self._file:
                self._file.close()

            # セッションIDを生成
            now = datetime.now()
            self._session_id = now.strftime("%Y%m%d_%H%M%S")

            # ディレクトリ作成
            self._output_dir.mkdir(parents=True, exist_ok=True)

            # ファイルパス生成
            filename = f"{self._file_prefix}_{self._session_id}.csv"
            self._file_path = self._output_dir / filename

            # ファイルを開いてヘッダーを書き込み
            self._file = open(self._file_path, 'w', newline='', encoding='utf-8')
            self._writer = csv.writer(self._file)
            self._writer.writerow(self._headers)
            self._file.flush()

            return self._session_id

    def write_row(self, data: List) -> None:
        """
        データ行を書き込み

        Args:
            data: 書き込むデータのリスト
        """
        with self._lock:
            if self._writer is None:
                return

            self._writer.writerow(data)
            self._file.flush()  # 即時書き込み（データ損失防止）

    def close(self) -> None:
        """ログファイルをクローズ"""
        with self._lock:
            if self._file:
                self._file.close()
                self._file = None
                self._writer = None

    @property
    def session_id(self) -> Optional[str]:
        """現在のセッションID"""
        return self._session_id

    @property
    def file_path(self) -> Optional[Path]:
        """現在のファイルパス"""
        return self._file_path

    @property
    def is_active(self) -> bool:
        """セッションがアクティブかどうか"""
        return self._file is not None
