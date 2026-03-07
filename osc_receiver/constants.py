"""
定数とユーティリティ関数
"""
import socket


def get_local_ip() -> str:
    """ローカルIPアドレスを取得"""
    try:
        # ダミー接続でローカルIPを取得
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "取得失敗"


# OSCデータタイプの定義
OSC_DATA_TYPES = {
    "eeg": {
        "name": "EEG生データ",
        "path": "/muse/eeg",
        "category": "EEG",
        "default": True
    },
    "delta": {
        "name": "Delta",
        "path": "/muse/elements/delta_absolute",
        "category": "帯域パワー",
        "default": True
    },
    "theta": {
        "name": "Theta",
        "path": "/muse/elements/theta_absolute",
        "category": "帯域パワー",
        "default": True
    },
    "alpha": {
        "name": "Alpha",
        "path": "/muse/elements/alpha_absolute",
        "category": "帯域パワー",
        "default": True
    },
    "beta": {
        "name": "Beta",
        "path": "/muse/elements/beta_absolute",
        "category": "帯域パワー",
        "default": True
    },
    "gamma": {
        "name": "Gamma",
        "path": "/muse/elements/gamma_absolute",
        "category": "帯域パワー",
        "default": True
    },
    "acc": {
        "name": "加速度計",
        "path": "/muse/acc",
        "category": "モーション",
        "default": False
    },
    "gyro": {
        "name": "ジャイロ",
        "path": "/muse/gyro",
        "category": "モーション",
        "default": False
    },
    "blink": {
        "name": "瞬目",
        "path": "/muse/elements/blink",
        "category": "イベント",
        "default": False
    },
    "jaw": {
        "name": "顎クレンチ",
        "path": "/muse/elements/jaw_clench",
        "category": "イベント",
        "default": False
    }
}
