# OpenMuse - 脳波リアルタイム可視化ツール

Muse脳波計（EEG）のデータをリアルタイムで受信・可視化するデスクトップアプリケーションです。
OBSと連携して、配信画面に脳波オーバーレイを表示することもできます。

## できること

- Muse脳波計のデータをリアルタイムで受信・表示
- 5つの脳波帯域（Delta/Theta/Alpha/Beta/Gamma）の可視化
- EEG生波形、スペクトログラム、3D姿勢表示
- OBS配信用のオーバーレイ（集中度ゲージ、脳波チャート、イベント検知）
- 瞬目・顎の動き検知

## 必要なもの

| 項目 | 説明 |
|------|------|
| Muse脳波計 | Muse 2 または Muse S |
| Mind Monitor | スマホアプリ（iOS/Android）。Museからのデータ中継に使用 |
| PC | Windows 10/11（Python 3.9以上） |
| （任意）OBS Studio | 配信にオーバーレイを表示する場合 |

---

## セットアップ手順

### 1. Pythonのインストール

Pythonがまだ入っていない場合は、以下の手順でインストールしてください。

1. https://www.python.org/downloads/ にアクセス
2. 「Download Python 3.x.x」をクリックしてダウンロード
3. インストーラーを起動
4. **「Add Python to PATH」にチェックを入れる**（重要）
5. 「Install Now」をクリック

インストール確認:
```
python --version
```
`Python 3.9.0` のようにバージョンが表示されればOKです。

### 2. プロジェクトのダウンロード

GitHubからダウンロードするか、Zipファイルを展開してください。

### 3. 仮想環境の作成

コマンドプロンプト（またはPowerShell）を開き、プロジェクトフォルダに移動して実行します。

```
cd OpenMuse-main
python -m venv .venv
```

### 4. 仮想環境の有効化

**Windows（コマンドプロンプト）:**
```
.venv\Scripts\activate
```

**Windows（PowerShell）:**
```
.venv\Scripts\Activate.ps1
```

プロンプトの先頭に `(.venv)` と表示されれば成功です。

### 5. 必要なパッケージのインストール

```
pip install -r requirements.txt
```

---

## 起動方法

仮想環境を有効化した状態で:

```
python run.py
```

または:

```
python -m osc_receiver
```

---

## Mind Monitorの設定

1. スマホでMind Monitorアプリを開く
2. Museヘッドバンドをペアリング
3. Mind Monitorの設定画面で:
   - **OSC Stream Target IP**: OpenMuseの画面に表示されるPCのIPアドレス
   - **OSC Stream Target Port**: `5000`（デフォルト）
4. Mind Monitorのメイン画面で「Stream」をタップ

OpenMuseの画面に「接続開始」ボタンを押してから、Mind Monitorでストリームを開始してください。

---

## 使い方

### メインウィンドウ

| ボタン/設定 | 説明 |
|------------|------|
| 接続開始/停止 | OSCデータの受信を開始/停止 |
| ログをファイルに保存 | 受信データをCSVファイルに記録 |
| EEG表示 | EEG生波形のリアルタイムグラフ |
| 帯域表示 | 5帯域パワーの時系列グラフ |
| イベント検知 | 瞬目・顎クレンチの検知モニター |
| モーション表示 | 頭の姿勢を3Dで可視化 |
| スペクトログラム | 周波数スペクトルのヒートマップ |

### OBSオーバーレイ設定

1. 「WebSocketサーバーを有効化」にチェック
2. 「ブラウザで開く」でオーバーレイ一覧を確認
3. OBSで「ブラウザソース」を追加
4. URLに `http://localhost:8765/オーバーレイ名.html` を入力

利用可能なオーバーレイ:

| オーバーレイ | 説明 |
|-------------|------|
| focus_gauge_fui.html | SF風デザインの集中度ゲージ |
| stacked_area_chart_fui.html | SF風デザインの脳波チャート |
| led_indicators.html | 瞬目・顎クレンチのLEDインジケーター |

---

## プロジェクト構成

```
OpenMuse-main/
├── run.py                  # 起動スクリプト
├── requirements.txt        # 依存パッケージ一覧
├── osc_receiver/           # メインパッケージ
│   ├── __init__.py         # パッケージ初期化
│   ├── __main__.py         # python -m 用エントリーポイント
│   ├── constants.py        # 定数定義（OSCデータタイプ等）
│   ├── core.py             # コアクラス（シグナル、バッファ、計算）
│   ├── communication.py    # 通信（OSC受信、WebSocket配信）
│   ├── windows.py          # 可視化ウィンドウ
│   └── main_window.py      # メインウィンドウ
├── overlays/               # OBSオーバーレイHTML
│   ├── focus_gauge_fui.html
│   ├── stacked_area_chart_fui.html
│   └── led_indicators.html
└── experimental/           # 実験的ツール（参考用）
    ├── fft_verification_gui.py
    ├── log_analyzer.py
    └── noise_detection.py
```

---

## トラブルシューティング

### 「python」コマンドが見つからない

Pythonインストール時に「Add Python to PATH」にチェックを入れ忘れた可能性があります。
Pythonを再インストールするか、手動でPATHに追加してください。

### Mind Monitorからデータが来ない

- PCとスマホが同じWi-Fiネットワークに接続されているか確認
- ファイアウォールがポート5000をブロックしていないか確認
- Mind MonitorのIPアドレスが正しいか確認（OpenMuseの画面に表示されるIP）

### WebSocketサーバーが起動しない

「ポート8765は既に使用されています」と表示される場合は、ポート番号を変更してください。

### pip install でエラーが出る

```
pip install --upgrade pip
pip install -r requirements.txt
```

Visual C++ Build Toolsが必要な場合があります。エラーメッセージに従ってインストールしてください。
