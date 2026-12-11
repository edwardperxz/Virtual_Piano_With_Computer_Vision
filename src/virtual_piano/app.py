"""Interactive application: camera -> hand tracking -> AR piano -> sound."""

from __future__ import annotations

import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .camera import FrameGrabber, open_camera
from .engine import PianoEngine
from .piano import PianoSurface, all_piano_notes

log = logging.getLogger(__name__)

WINDOW_NAME = "Virtual Piano"
NAVY, PANEL = (24, 29, 36), (39, 49, 58)
TEXT, MUTED = (242, 244, 238), (164, 178, 183)
ACCENT, GOLD, SUCCESS = (74, 188, 214), (86, 190, 230), (104, 216, 151)
WARNING = (60, 120, 240)


def default_calibration_path() -> Path:
    if sys.platform.startswith("win"):
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return base / "virtual-piano" / "calibration.json"


@dataclass
class Settings:
    camera_index: int | None = None
    camera_name: str | None = None
    width: int = 1280
    height: int = 720
    mirror: bool = True
    fullscreen: bool = False
    volume: int = 100
    model_complexity: int = 0
    confidence: float = 0.8
    calibration_path: Path = None  # type: ignore[assignment]
    use_saved_calibration: bool = False
    sound_dir: Path | None = None
    show_skeleton: bool = True

    def __post_init__(self):
        if self.calibration_path is None:
            self.calibration_path = default_calibration_path()


class PianoApp:
    def __init__(self, settings: Settings):
        from .audio import SoundPlayer
        from .vision import HandDetector

        self.settings = settings
        # Decoding and pitch-shifting samples takes a couple of seconds: overlap it
        # with camera start-up and desk detection.
        audio_pool = ThreadPoolExecutor(max_workers=1)
        audio_future = audio_pool.submit(self._load_audio, SoundPlayer, settings)
        capture, self.camera_label = open_camera(
            settings.camera_index, settings.camera_name, settings.width, settings.height)
        self.capture = FrameGrabber(capture)
        first = self._read_frame()
        if first is None:
            self.capture.release()
            raise RuntimeError("The camera opened but returned no frames.")
        self.frame_size = (first.shape[1], first.shape[0])
        self.surface = self._initial_surface(first)
        self.detector = HandDetector(model_complexity=settings.model_complexity,
                                     confidence=settings.confidence)
        try:
            self.player = audio_future.result()
        except Exception:
            self.capture.release()
            raise
        finally:
            audio_pool.shutdown()
        self.engine = PianoEngine()
        self.editing = False
        self.sustain = False
        self.show_help = False
        self.show_skeleton = settings.show_skeleton
        self.dragged_corner: int | None = None
        self.message = ("Piano placed automatically. Press C to adjust it.", time.monotonic() + 4)
        self.fps = 0.0
        self._pending_frame = first

    @staticmethod
    def _load_audio(player_class, settings):
        player = player_class(all_piano_notes(), settings.sound_dir)
        player.set_master_volume(settings.volume)
        player.warm_up()
        return player

    # ---------------------------------------------------------------- camera
    def _read_frame(self, timeout: float = 3.0):
        frame = self.capture.read(timeout)
        if frame is None:
            return None
        return cv2.flip(frame, 1) if self.settings.mirror else frame

    def _initial_surface(self, first) -> PianoSurface:
        width, height = self.frame_size
        path = self.settings.calibration_path
        if self.settings.use_saved_calibration:
            saved = PianoSurface.load(path, width, height)
            if saved is not None:
                return saved
        # The camera may have moved since last time, so re-estimate from a few frames.
        frames = [first] + [f for f in (self._read_frame() for _ in range(4)) if f is not None]
        detected = PianoSurface.auto_from_frames(frames)
        if detected is not None:
            saved = PianoSurface.load(path, width, height)
            if saved is not None:  # keep the player's chosen orientation
                detected.reverse_depth = saved.reverse_depth
                detected._update_transform()
            return detected
        return PianoSurface.load(path, width, height) or PianoSurface.default(width, height)

    # ----------------------------------------------------------------- input
    def _on_mouse(self, event, x, y, _flags, _param):
        if not self.editing:
            return
        try:
            _, _, window_width, window_height = cv2.getWindowImageRect(WINDOW_NAME)
        except cv2.error:
            window_width = window_height = 0
        if window_width > 0 and window_height > 0:  # clicks arrive in window pixels
            x = int(x * self.frame_size[0] / window_width)
            y = int(y * self.frame_size[1] / window_height)
        if event == cv2.EVENT_LBUTTONDOWN:
            distances = np.linalg.norm(self.surface.corners - np.float32([x, y]), axis=1)
            nearest = int(np.argmin(distances))
            grab_radius = max(35, self.frame_size[0] // 40)
            if distances[nearest] < grab_radius:
                self.dragged_corner = nearest
        elif event == cv2.EVENT_MOUSEMOVE and self.dragged_corner is not None:
            self.surface.set_corner(self.dragged_corner, (x, y))
        elif event == cv2.EVENT_LBUTTONUP:
            self.dragged_corner = None

    def _notify(self, text: str, seconds: float = 2.5) -> None:
        log.info(text)
        self.message = (text, time.monotonic() + seconds)

    def _apply_events(self, events) -> None:
        for event in events:
            if event.kind == "press":
                self.player.play_note(event.note, event.velocity)
            elif not self.sustain:
                self.player.release_note(event.note)

    def _handle_key(self, key: int, camera_frame) -> bool:
        """Return False to quit."""
        if key in (ord("q"), 27):
            return False
        width, height = self.frame_size
        if key == ord("f"):
            mode = cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN)
            target = cv2.WINDOW_NORMAL if mode == cv2.WINDOW_FULLSCREEN else cv2.WINDOW_FULLSCREEN
            cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, target)
        elif key in (ord("+"), ord("=")):
            self.player.set_master_volume(self.player.volume_percent + 10)
        elif key in (ord("-"), ord("_")):
            self.player.set_master_volume(self.player.volume_percent - 10)
        elif key == ord("h"):
            self.show_help = not self.show_help
        elif key == ord("k"):
            self.show_skeleton = not self.show_skeleton
        elif key in (ord("p"), 32):
            self.sustain = not self.sustain
            if not self.sustain:
                for note in all_piano_notes():
                    if note not in self.engine.pressed_notes:
                        self.player.release_note(note)
            self._notify(f"Sustain {'ON' if self.sustain else 'OFF'}")
        elif key == ord("c"):
            self.editing = not self.editing
            self._apply_events(self.engine.release_all().events)
            if self.editing:
                self._notify("Drag the orange corners, then press S to save.", 4)
        elif key == ord("s") and self.editing:
            self.surface.save(self.settings.calibration_path, width, height)
            self.editing = False
            self._notify(f"Calibration saved to {self.settings.calibration_path}")
        elif key == ord("a"):
            detected = PianoSurface.auto_from_desk(camera_frame)
            if detected:
                reverse = self.surface.reverse_depth
                self.surface = PianoSurface(detected, reverse_depth=reverse)
                self._notify("Desk edge detected. Adjust if needed, then press S.")
            else:
                self._notify("No desk edge found. Drag the corners manually.")
            self.editing = True
        elif key == ord("o"):
            self.surface.toggle_depth_orientation()
            self._notify("Keyboard orientation flipped.")
        elif key == ord("r") and self.editing:
            self.surface = PianoSurface.default(width, height)
        return True

    # ------------------------------------------------------------------ draw
    def _draw_hud(self, frame) -> None:
        height, width = frame.shape[:2]
        font, bold = cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX
        cv2.rectangle(frame, (0, 0), (width, 64), NAVY, -1)
        cv2.line(frame, (0, 64), (width, 64), GOLD, 2, cv2.LINE_AA)
        cv2.putText(frame, "VIRTUAL PIANO", (24, 30), bold, 0.7, TEXT, 1, cv2.LINE_AA)
        cv2.putText(frame, "H for help", (26, 52), font, 0.4, MUTED, 1, cv2.LINE_AA)
        status = f"{self.camera_label[:28]}  |  {self.fps:4.1f} FPS  |  VOL {self.player.volume_percent}%"
        if self.sustain:
            status += "  |  SUSTAIN"
        (text_width, _), _ = cv2.getTextSize(status, font, 0.45, 1)
        fps_color = SUCCESS if self.fps >= 20 else WARNING
        cv2.circle(frame, (width - text_width - 40, 36), 6, fps_color, -1, cv2.LINE_AA)
        cv2.putText(frame, status, (width - text_width - 24, 41), font, 0.45, TEXT, 1, cv2.LINE_AA)

        panel_top = height - 58
        cv2.rectangle(frame, (14, panel_top), (width - 14, height - 14), PANEL, -1)
        if self.editing:
            cv2.rectangle(frame, (26, panel_top + 10), (150, panel_top + 34), ACCENT, -1)
            cv2.putText(frame, "CALIBRATION", (34, panel_top + 28), font, 0.45, NAVY, 1, cv2.LINE_AA)
            cv2.putText(frame, "Drag corners | A auto | O flip | R reset | S save | C cancel",
                        (166, panel_top + 28), font, 0.48, TEXT, 1, cv2.LINE_AA)
        else:
            cv2.putText(frame, "NOTES", (28, panel_top + 28), font, 0.45, MUTED, 1, cv2.LINE_AA)
            active = "  ".join(sorted(self.engine.pressed_notes, key=_note_order)) or "-"
            cv2.putText(frame, active, (100, panel_top + 29), bold, 0.6, SUCCESS, 1, cv2.LINE_AA)
            bar_x, bar_w = width - 240, 200
            cv2.rectangle(frame, (bar_x, panel_top + 18), (bar_x + bar_w, panel_top + 24), (75, 84, 90), -1)
            fill = int(bar_w * self.player.volume_percent / 200)
            cv2.rectangle(frame, (bar_x, panel_top + 18), (bar_x + fill, panel_top + 24), GOLD, -1)

        text, until = self.message
        if text and time.monotonic() < until:
            (tw, th), _ = cv2.getTextSize(text, font, 0.6, 1)
            x = (width - tw) // 2
            cv2.rectangle(frame, (x - 14, 80), (x + tw + 14, 80 + th + 20), NAVY, -1)
            cv2.putText(frame, text, (x, 80 + th + 10), font, 0.6, TEXT, 1, cv2.LINE_AA)

        if self.show_help:
            lines = [
                "Strike down with a fingertip over a key to play it.",
                "Faster strikes are louder. Chords work with any fingers.",
                "",
                "C  calibrate / cancel      A  auto-detect desk",
                "O  flip keyboard side      S  save calibration",
                "P / SPACE  sustain pedal   K  toggle hand skeleton",
                "+ / -  volume              F  fullscreen",
                "H  close help              Q / ESC  quit",
            ]
            box_w, box_h = 560, 30 + 26 * len(lines)
            x0, y0 = (width - box_w) // 2, (height - box_h) // 2
            cv2.rectangle(frame, (x0, y0), (x0 + box_w, y0 + box_h), NAVY, -1)
            cv2.rectangle(frame, (x0, y0), (x0 + box_w, y0 + box_h), GOLD, 1)
            for i, line in enumerate(lines):
                cv2.putText(frame, line, (x0 + 22, y0 + 34 + 26 * i), font, 0.5, TEXT, 1, cv2.LINE_AA)

    # ------------------------------------------------------------------- run
    def run(self) -> None:
        from .vision import draw_skeleton, restore_hands

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_NAME, min(1280, self.frame_size[0]), min(720, self.frame_size[1]))
        if self.settings.fullscreen:
            cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.setMouseCallback(WINDOW_NAME, self._on_mouse)
        fps_started, frame_count = time.monotonic(), 0

        try:
            while True:
                frame = self._pending_frame
                self._pending_frame = None
                if frame is None:
                    frame = self._read_frame()
                    if frame is None:
                        log.error("Camera stopped delivering frames.")
                        break
                if (frame.shape[1], frame.shape[0]) != self.frame_size:
                    frame = cv2.resize(frame, self.frame_size)
                camera_frame = frame.copy()
                now = time.monotonic()
                frame_count += 1
                if now - fps_started >= 1.0:
                    self.fps = frame_count / (now - fps_started)
                    fps_started, frame_count = now, 0

                hands = self.detector.detect(camera_frame)
                result = self.engine.process(hands, self.surface, self.frame_size, now,
                                             playing=not self.editing)
                self._apply_events(result.events)

                self.surface.draw(frame, self.engine.pressed_notes, self.editing)
                if result.hands:
                    restore_hands(frame, camera_frame, result.hands.values())
                    if self.show_skeleton:
                        draw_skeleton(frame, result.hands.values())
                for tip in result.fingertips:
                    color = (70, 220, 100) if tip.pressed else (40, 90, 240)
                    center = (int(tip.position[0]), int(tip.position[1]))
                    cv2.circle(frame, center, 6, color, 2, cv2.LINE_AA)
                    if tip.note:
                        cv2.putText(frame, tip.note, (center[0] + 9, center[1] - 8),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
                self._draw_hud(frame)
                cv2.imshow(WINDOW_NAME, frame)

                key = cv2.waitKey(1) & 0xFF
                if key != 255 and not self._handle_key(key, camera_frame):
                    break
                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break  # window closed with the mouse
        finally:
            self.close()

    def close(self) -> None:
        self.capture.release()
        self.detector.close()
        self.player.close()
        cv2.destroyAllWindows()


def _note_order(note: str) -> int:
    from .piano import note_to_midi

    return note_to_midi(note)
