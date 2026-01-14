"""
OpenMuse - Muse EEG ニューロフィードバック OBSオーバーレイ

使い方:
    python main.py --port 5000

表示指標（目標.mdに対応）:
    - Theta: 注意散漫 -> 低いほど良い
    - Alpha: 処理モード -> バランスが大事
    - Beta/SMR: 静止集中 -> 高いほど良い

OBS設定:
    1. ウィンドウキャプチャでこのウィンドウを選択
    2. フィルタ「クロマキー」を追加（色: #00FF00）
"""
import sys
import argparse
from pathlib import Path

from PyQt5 import QtWidgets

from src.domain.band_registry import BandRegistry
from src.domain.threshold_analyzer import DynamicThresholdAnalyzer
from src.domain.fft_analyzer import FFTBandExtractor
from src.domain.focus_score_calculator import FocusScoreCalculator
from src.application.data_buffer import EEGDataBuffer
from src.application.feedback_service import FeedbackService
from src.application.focus_score_service import FocusScoreService
from src.application.eeg_logger_service import EEGLoggerService
from src.infrastructure.config_loader import load_config, ConfigLoader
from src.infrastructure.osc_server import OSCServer
from src.infrastructure.audio_player import AudioFeedbackPlayer
from src.presentation.main_window import OBSOverlayWindow


def print_startup_info(config, band_registry: BandRegistry, port: int) -> None:
    """起動時の情報を表示"""
    print("=" * 50)
    print("OpenMuse - EEG Overlay for OBS")
    print("=" * 50)
    print(f"Window size: {config.ui_width}x{config.ui_height}")
    print(f"Background: {config.chroma_key_color} (Chroma Key Green)")
    print(f"OSC Port: {port}")
    print()

    # パワータイプと移動平均の情報
    print(f"Power type: {config.power_type.value}")
    if config.moving_average and config.moving_average.enabled:
        print(f"Moving average: {config.moving_average.window_seconds}s window")
    else:
        print("Moving average: DISABLED")
    print()

    print("Registered bands:")
    for band in band_registry.get_all():
        direction_str = {
            "decrease": "low is good",
            "increase": "high is good",
            "balance": "balance is good"
        }.get(band.target_direction.value, "")
        print(f"  - {band.display_name} ({band.color}): {direction_str}")
        print(f"      OSC: {band.osc_path}")
    print()
    print("Mind Monitorの設定:")
    print(f"  - OSC Stream: ON")
    print(f"  - IP Address: <このPCのIP>")
    print(f"  - Port: {port}")
    print()
    print("OBSの設定:")
    print("  1. ウィンドウキャプチャでこのウィンドウを選択")
    print("  2. フィルタ「クロマキー」を追加")
    print("  3. キーカラータイプ: 緑")
    print("=" * 50)


def main():
    parser = argparse.ArgumentParser(description="OpenMuse - OBS EEG Overlay")
    parser.add_argument(
        "--port", type=int, default=None,
        help="OSC port (default: from config or 5000)"
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to config file (default: config/settings.yaml)"
    )
    parser.add_argument(
        "--debug", action="store_true",
        help="Enable debug output"
    )
    parser.add_argument(
        "--no-audio", action="store_true",
        help="Disable audio feedback"
    )
    args = parser.parse_args()

    # 設定読み込み
    config_path = Path(args.config) if args.config else None
    config, band_registry = load_config(config_path)

    # センサー設定読み込み
    config_loader = ConfigLoader(config_path)
    sensor_config = config_loader.get_sensor_config()

    # ポートはコマンドライン引数を優先
    port = args.port if args.port else config.server_port

    # データバッファ
    data_buffer = EEGDataBuffer(
        band_registry,
        max_band_samples=config.max_band_samples,
        max_eeg_points=config.max_eeg_points,
        moving_average_config=config.moving_average,
        sensor_config=sensor_config
    )

    # 音声フィードバック（オプション）
    audio_player = None
    feedback_service = None

    if config.feedback_enabled and not args.no_audio:
        # 音声プレイヤー
        good_sound = None
        if config.good_state_sound:
            good_sound = Path(config.good_state_sound)
            if not good_sound.is_absolute():
                good_sound = Path(__file__).parent / good_sound

        bad_sound = None
        if config.bad_state_sound:
            bad_sound = Path(config.bad_state_sound)
            if not bad_sound.is_absolute():
                bad_sound = Path(__file__).parent / bad_sound

        audio_player = AudioFeedbackPlayer(
            good_state_sound=good_sound,
            bad_state_sound=bad_sound
        )

        # 閾値分析
        threshold_analyzer = DynamicThresholdAnalyzer(
            window_size=config.threshold_window_size,
            sensitivity=config.threshold_sensitivity
        )

        # フィードバックサービス
        feedback_service = FeedbackService(
            band_registry=band_registry,
            threshold_analyzer=threshold_analyzer,
            on_good_state=audio_player.play_good_feedback,
            on_bad_state=audio_player.stop_feedback
        )

        # データバッファの更新コールバックを設定
        def on_band_update(band_name: str, value: float):
            feedback_service.process_single_band(band_name, value)

        data_buffer.set_band_update_callback(on_band_update)

    # OSCサーバー
    osc_server = OSCServer(
        port=port,
        host=config.server_host,
        band_registry=band_registry,
        data_buffer=data_buffer,
        debug=args.debug
    )
    osc_server.start()

    # Focus Scoreサービス（オプション）
    focus_score_service = None
    if config.focus_score and config.focus_score.enabled:
        focus_config = config.focus_score

        # FFT抽出器
        fft_extractor = FFTBandExtractor(
            sample_rate=focus_config.fft_sample_rate,
            window_size=focus_config.fft_window_size
        )

        # Focus Score計算器
        calculator = FocusScoreCalculator(
            smoothing_factor=focus_config.smoothing_factor,
            use_natural_log=focus_config.use_natural_log
        )

        # Focus Scoreサービス
        focus_score_service = FocusScoreService(
            data_buffer=data_buffer,
            calculator=calculator,
            fft_extractor=fft_extractor,
            low_beta_freq_low=focus_config.low_beta_freq_low,
            low_beta_freq_high=focus_config.low_beta_freq_high,
            theta_freq_low=focus_config.theta_freq_low,
            theta_freq_high=focus_config.theta_freq_high
        )

    # ログサービス（オプション）
    eeg_logger = None
    if config.log_config and config.log_config.enabled:
        eeg_logger = EEGLoggerService(
            config=config.log_config,
            band_registry=band_registry,
            data_buffer=data_buffer,
            feedback_service=feedback_service,
            focus_score_service=focus_score_service
        )
        eeg_logger.start()

    # Qt アプリケーション
    app = QtWidgets.QApplication(sys.argv)
    window = OBSOverlayWindow(
        data_buffer,
        band_registry,
        config,
        focus_score_service=focus_score_service
    )

    # 起動情報表示
    print_startup_info(config, band_registry, port)

    if config.feedback_enabled and not args.no_audio:
        print("Audio feedback: ENABLED")
        if audio_player and audio_player.is_initialized:
            print(f"  Good state sound: {config.good_state_sound or 'None'}")
        else:
            print("  Warning: Audio not initialized (pygame not installed?)")
    else:
        print("Audio feedback: DISABLED")
    print()

    # Focus Score情報
    if focus_score_service:
        print("Focus Score: ENABLED")
        print(f"  Formula: Log(Low Beta) / Log(Theta)")
        print(f"  Low Beta range: {config.focus_score.low_beta_freq_low}-{config.focus_score.low_beta_freq_high} Hz")
        print(f"  Theta range: {config.focus_score.theta_freq_low}-{config.focus_score.theta_freq_high} Hz")
        print(f"  Source: AF7/AF8 channels (FFT)")
    else:
        print("Focus Score: DISABLED")
    print()

    # ログ情報
    if eeg_logger:
        print("EEG Logging: ENABLED")
        print(f"  Session ID: {eeg_logger.session_id}")
        print(f"  Output: {eeg_logger.file_path}")
        print(f"  Interval: {config.log_config.interval_seconds}s")
    else:
        print("EEG Logging: DISABLED")
    print()

    # センサー情報
    print("Sensors:")
    print(f"  Motion (Acc/Gyro): {'ENABLED' if sensor_config.motion_enabled else 'DISABLED'}")
    print(f"  Signal Quality: {'ENABLED' if sensor_config.signal_quality_enabled else 'DISABLED'}")
    print(f"  Battery: {'ENABLED' if sensor_config.battery_enabled else 'DISABLED'}")
    print(f"  Events (Blink/Jaw): {'ENABLED' if sensor_config.events_enabled else 'DISABLED'}")
    print()

    window.show()

    # アプリケーション終了時のクリーンアップ
    def cleanup():
        osc_server.stop()
        if audio_player:
            audio_player.cleanup()
        if eeg_logger:
            eeg_logger.stop()

    app.aboutToQuit.connect(cleanup)

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
