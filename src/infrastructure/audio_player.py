"""
音声フィードバックプレイヤー - 音声再生

良好状態時の音声フィードバックを再生する。
"""
import threading
from pathlib import Path
from typing import Optional

try:
    import pygame
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False


class AudioFeedbackPlayer:
    """
    音声フィードバック再生

    良好状態時にフィードバック音を再生し、
    状態が変わったら停止する。
    """

    def __init__(
        self,
        good_state_sound: Optional[Path] = None,
        bad_state_sound: Optional[Path] = None,
        loop: bool = True,
        volume: float = 0.7
    ):
        """
        Args:
            good_state_sound: 良好状態時の音声ファイルパス
            bad_state_sound: 悪化時の音声ファイルパス（Noneの場合は無音）
            loop: 良好状態が続く間ループ再生するか
            volume: 音量（0.0-1.0）
        """
        self._good_sound_path = good_state_sound
        self._bad_sound_path = bad_state_sound
        self._loop = loop
        self._volume = volume
        self._is_playing = False
        self._initialized = False
        self._lock = threading.Lock()

        self._init_pygame()

    def _init_pygame(self) -> None:
        """pygameを初期化"""
        if not PYGAME_AVAILABLE:
            print("Warning: pygame not installed. Audio feedback disabled.")
            return

        try:
            pygame.mixer.init()
            self._initialized = True
        except Exception as e:
            print(f"Warning: Failed to initialize pygame mixer: {e}")
            self._initialized = False

    def play_good_feedback(self) -> None:
        """良好状態のフィードバック音を再生"""
        if not self._initialized or not self._good_sound_path:
            return

        with self._lock:
            if self._is_playing:
                return

            try:
                if self._good_sound_path.exists():
                    pygame.mixer.music.load(str(self._good_sound_path))
                    pygame.mixer.music.set_volume(self._volume)

                    if self._loop:
                        pygame.mixer.music.play(loops=-1)  # 無限ループ
                    else:
                        pygame.mixer.music.play()

                    self._is_playing = True
                    print(f"Playing good feedback: {self._good_sound_path}")
                else:
                    print(f"Warning: Sound file not found: {self._good_sound_path}")
            except Exception as e:
                print(f"Error playing sound: {e}")

    def play_bad_feedback(self) -> None:
        """悪化時のフィードバック音を再生（または停止）"""
        self.stop_feedback()

        if not self._initialized or not self._bad_sound_path:
            return

        with self._lock:
            try:
                if self._bad_sound_path.exists():
                    pygame.mixer.music.load(str(self._bad_sound_path))
                    pygame.mixer.music.set_volume(self._volume)
                    pygame.mixer.music.play()
                    print(f"Playing bad feedback: {self._bad_sound_path}")
            except Exception as e:
                print(f"Error playing sound: {e}")

    def stop_feedback(self) -> None:
        """フィードバック音を停止"""
        if not self._initialized:
            return

        with self._lock:
            try:
                pygame.mixer.music.stop()
                self._is_playing = False
            except Exception as e:
                print(f"Error stopping sound: {e}")

    def set_volume(self, volume: float) -> None:
        """
        音量を設定

        Args:
            volume: 音量（0.0-1.0）
        """
        self._volume = max(0.0, min(1.0, volume))
        if self._initialized:
            try:
                pygame.mixer.music.set_volume(self._volume)
            except Exception:
                pass

    def set_loop(self, loop: bool) -> None:
        """
        ループ設定を変更

        Args:
            loop: ループ再生するか
        """
        self._loop = loop

    @property
    def is_playing(self) -> bool:
        """再生中かどうか"""
        return self._is_playing

    @property
    def is_initialized(self) -> bool:
        """初期化済みかどうか"""
        return self._initialized

    @property
    def volume(self) -> float:
        """現在の音量"""
        return self._volume

    def cleanup(self) -> None:
        """リソースを解放"""
        if self._initialized:
            try:
                pygame.mixer.quit()
            except Exception:
                pass
            self._initialized = False
