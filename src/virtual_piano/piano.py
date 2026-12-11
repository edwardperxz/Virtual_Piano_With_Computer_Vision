"""88-key piano model projected onto the desk plane with a perspective transform."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
WHITE_PITCHES = {"C", "D", "E", "F", "G", "A", "B"}
LOWEST_MIDI = 21  # A0
HIGHEST_MIDI = 108  # C8


def midi_to_note(midi: int) -> str:
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


def note_to_midi(note: str) -> int:
    """Convert names such as ``C4`` or ``F#3`` to MIDI numbers."""
    pitch, octave = note[:-1], int(note[-1])
    return 12 * (octave + 1) + NOTE_NAMES.index(pitch)


def all_piano_notes() -> list[str]:
    return [midi_to_note(midi) for midi in range(LOWEST_MIDI, HIGHEST_MIDI + 1)]


class PianoSurface:
    """A full-size keyboard (1230 x 300 mm) anchored to four image corners."""

    REAL_WIDTH_MM = 1230.0
    REAL_DEPTH_MM = 300.0
    BLACK_KEY_DEPTH_RATIO = 0.62
    BLACK_KEY_HALF_WIDTH = 0.30  # relative to a white key

    def __init__(self, corners, white_keys: int = 52, reverse_depth: bool = True):
        self.corners = self._order_corners(corners)
        self.white_keys = white_keys
        self.reverse_depth = reverse_depth
        self.width = self.REAL_WIDTH_MM
        self.height = self.REAL_DEPTH_MM
        self.keys = self._build_white_keys()
        self.black_keys = self._build_black_keys()
        self._update_transform()

    # ------------------------------------------------------------------ setup
    @staticmethod
    def _order_corners(corners) -> np.ndarray:
        """Return corners as top-left, top-right, bottom-right, bottom-left."""
        points = np.asarray(corners, dtype=np.float32).reshape(4, 2)
        sums = points.sum(axis=1)
        differences = points[:, 1] - points[:, 0]
        return np.float32([
            points[np.argmin(sums)],
            points[np.argmin(differences)],
            points[np.argmax(sums)],
            points[np.argmax(differences)],
        ])

    @classmethod
    def default(cls, frame_width: int, frame_height: int) -> PianoSurface:
        top = max(40, int(frame_height * 0.25))
        bottom = min(frame_height - 18, int(frame_height * 0.88))
        margin = max(18, int(frame_width * 0.06))
        return cls([(margin, top), (frame_width - margin, top),
                    (frame_width - margin, bottom), (margin, bottom)])

    @staticmethod
    def auto_from_desk(frame) -> list[tuple[int, int]] | None:
        """Estimate a desk-plane quadrilateral from its dominant front edge."""
        frame_height, frame_width = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(gray, 30, 100)
        lines = cv2.HoughLinesP(
            edges, 1, np.pi / 180, threshold=40,
            minLineLength=max(90, int(frame_width * 0.20)), maxLineGap=50,
        )
        candidates = []
        if lines is not None:
            for line in lines[:, 0]:
                x1, y1, x2, y2 = map(int, line)
                length = float(np.hypot(x2 - x1, y2 - y1))
                if abs(y2 - y1) <= max(10, int(frame_height * 0.12)):
                    y = (y1 + y2) // 2
                    if frame_height * 0.45 <= y <= frame_height * 0.95:
                        candidates.append((length, x1, y1, x2, y2))
        if not candidates:
            return None

        # Prefer long lines that are low in the frame (closest to the player).
        _, x1, y1, x2, y2 = max(
            candidates, key=lambda item: item[0] * (1 + ((item[2] + item[4]) / 2) / frame_height)
        )
        line_start = np.float32([x1, y1])
        line_end = np.float32([x2, y2])
        direction = line_end - line_start
        direction /= max(np.linalg.norm(direction), 1.0)
        if direction[0] < 0:
            direction *= -1
            line_start, line_end = line_end, line_start
        normal = np.float32([-direction[1], direction[0]])
        if normal[1] > 0:
            normal *= -1

        center = (line_start + line_end) / 2
        slope = direction[1] / max(direction[0], 0.001)
        left_x, right_x = 0.0, float(frame_width - 1)
        bottom_left = np.float32([left_x, center[1] + slope * (left_x - center[0])])
        bottom_right = np.float32([right_x, center[1] + slope * (right_x - center[0])])
        depth = frame_height * 0.58
        top_left = bottom_left + normal * depth
        top_right = bottom_right + normal * depth
        top_left[0], top_right[0] = left_x, right_x
        limits = [frame_width - 1, frame_height - 1]
        top_left = np.clip(top_left, [0, 0], limits)
        top_right = np.clip(top_right, [0, 0], limits)
        bottom_left = np.clip(bottom_left, [0, 0], limits)
        bottom_right = np.clip(bottom_right, [0, 0], limits)
        if abs(float(bottom_left[1] - top_left[1])) < frame_height * 0.1:
            return None
        return [tuple(int(v) for v in p) for p in (top_left, top_right, bottom_right, bottom_left)]

    @classmethod
    def auto_from_frames(cls, frames) -> PianoSurface | None:
        """Median of the per-frame estimates, robust against a noisy frame."""
        detected = [c for frame in frames if (c := cls.auto_from_desk(frame)) is not None]
        if not detected:
            return None
        return cls(np.median(np.float32(detected), axis=0))

    # ------------------------------------------------------------ persistence
    @classmethod
    def load(cls, path: Path, frame_width: int, frame_height: int) -> PianoSurface | None:
        """Load a saved layout, rescaled if the camera resolution changed."""
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            corners = np.float32(data["corners"]).reshape(4, 2)
            saved_size = data.get("frame_size")
            if saved_size and saved_size[0] > 0 and saved_size[1] > 0:
                corners *= np.float32([frame_width / saved_size[0], frame_height / saved_size[1]])
            return cls(corners, reverse_depth=bool(data.get("reverse_depth", True)))
        except (OSError, KeyError, TypeError, ValueError):
            return None

    def save(self, path: Path, frame_width: int, frame_height: int) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "corners": self.corners.round(2).tolist(),
            "reverse_depth": self.reverse_depth,
            "frame_size": [int(frame_width), int(frame_height)],
        }, indent=2), encoding="utf-8")

    # -------------------------------------------------------------- geometry
    def _update_transform(self) -> None:
        destination = np.float32([[0, 0], [self.width, 0], [self.width, self.height], [0, self.height]])
        self.to_surface = cv2.getPerspectiveTransform(self.corners, destination)
        self.to_image = cv2.getPerspectiveTransform(destination, self.corners)
        self._white_polygons = [self._key_polygon(key) for key in self.keys]
        self._black_polygons = [self._key_polygon(key) for key in self.black_keys]
        self._outline = np.int32([
            self.image_point((0, 0)), self.image_point((self.width, 0)),
            self.image_point((self.width, self.height)), self.image_point((0, self.height)),
        ])

    def _oriented_y(self, value: float) -> float:
        return self.height - value if self.reverse_depth else value

    def _key_polygon(self, key) -> np.ndarray:
        y1, y2 = self._oriented_y(key["y1"]), self._oriented_y(key["y2"])
        points = np.float32([[key["x1"], y1], [key["x2"], y1], [key["x2"], y2], [key["x1"], y2]])
        return np.int32(cv2.perspectiveTransform(points[None], self.to_image)[0])

    def set_corner(self, index: int, point) -> None:
        self.corners[index] = point
        self._update_transform()

    def toggle_depth_orientation(self) -> None:
        self.reverse_depth = not self.reverse_depth
        self._update_transform()

    def map_point(self, point) -> tuple[float, float]:
        mapped = cv2.perspectiveTransform(np.float32([[point]]), self.to_surface)[0, 0]
        return float(mapped[0]), float(mapped[1])

    def interaction_point(self, point) -> tuple[float, float]:
        """Map a camera point into piano millimetres seen from the player's side.

        ``y`` grows from the far edge (0) towards the player (``height``).
        """
        x, y = self.map_point(point)
        return x, self._oriented_y(y)

    def image_point(self, point) -> tuple[int, int]:
        mapped = cv2.perspectiveTransform(np.float32([[point]]), self.to_image)[0, 0]
        return int(mapped[0]), int(mapped[1])

    def _build_white_keys(self):
        keys = []
        white_width = self.width / self.white_keys
        for midi in range(LOWEST_MIDI, HIGHEST_MIDI + 1):
            if NOTE_NAMES[midi % 12] not in WHITE_PITCHES:
                continue
            index = len(keys)
            keys.append({"note": midi_to_note(midi), "x1": index * white_width,
                         "x2": (index + 1) * white_width, "y1": 0.0, "y2": self.height})
        return keys

    def _build_black_keys(self):
        black_keys = []
        white_width = self.width / self.white_keys
        white_index = 0
        for midi in range(LOWEST_MIDI, HIGHEST_MIDI + 1):
            if NOTE_NAMES[midi % 12] in WHITE_PITCHES:
                white_index += 1
                continue
            center = white_index * white_width
            black_keys.append({
                "note": midi_to_note(midi),
                "x1": center - white_width * self.BLACK_KEY_HALF_WIDTH,
                "x2": center + white_width * self.BLACK_KEY_HALF_WIDTH,
                "y1": 0.0,
                "y2": self.height * self.BLACK_KEY_DEPTH_RATIO,
            })
        return black_keys

    def notes(self) -> list[str]:
        return [key["note"] for key in self.keys + self.black_keys]

    def hit_test(self, point) -> str | None:
        return self.hit_test_local(*self.interaction_point(point))

    def hit_test_local(self, x: float, y: float) -> str | None:
        if not (0 <= x <= self.width and 0 <= y <= self.height):
            return None
        for key in self.black_keys:  # black keys sit on top, as on a real piano
            if key["x1"] <= x <= key["x2"] and key["y1"] <= y <= key["y2"]:
                return key["note"]
        index = min(self.white_keys - 1, int(x / (self.width / self.white_keys)))
        return self.keys[index]["note"]

    def contact_ratio(self, point) -> float:
        """Return 0..1 from the far edge to the player's front edge."""
        _, y = self.interaction_point(point)
        return y / self.height

    # --------------------------------------------------------------- drawing
    def draw(self, frame, pressed_notes=(), editing: bool = False) -> None:
        overlay = frame.copy()
        pressed_notes = set(pressed_notes)
        for key, polygon in zip(self.keys, self._white_polygons):
            color = (70, 190, 245) if key["note"] in pressed_notes else (220, 230, 235)
            cv2.fillConvexPoly(overlay, polygon, color)
            cv2.polylines(overlay, [polygon], True, (25, 35, 45), 1, cv2.LINE_AA)
        for key, polygon in zip(self.black_keys, self._black_polygons):
            color = (45, 145, 220) if key["note"] in pressed_notes else (25, 30, 38)
            cv2.fillConvexPoly(overlay, polygon, color)
            cv2.polylines(overlay, [polygon], True, (8, 8, 8), 1, cv2.LINE_AA)
        for key in self.keys:  # octave labels help the player find their way
            if key["note"].startswith("C"):
                anchor = self.image_point((key["x1"] + 2, self._oriented_y(self.height - 12)))
                cv2.putText(overlay, key["note"], anchor, cv2.FONT_HERSHEY_SIMPLEX,
                            0.35, (90, 100, 110), 1, cv2.LINE_AA)

        cv2.addWeighted(overlay, 0.68, frame, 0.32, 0, frame)
        cv2.polylines(frame, [self._outline], True, (70, 210, 255), 2, cv2.LINE_AA)
        front_y = 0 if self.reverse_depth else self.height
        cv2.line(frame, self.image_point((0, front_y)), self.image_point((self.width, front_y)),
                 (70, 210, 255), 3, cv2.LINE_AA)
        label_y = 18 if self.reverse_depth else self.height - 18
        cv2.putText(frame, "FRONT", self.image_point((self.width * 0.47, label_y)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

        if editing:
            for index, corner in enumerate(self.corners):
                point = tuple(int(v) for v in corner)
                cv2.circle(frame, point, 17, (0, 200, 255), -1)
                cv2.circle(frame, point, 22, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(frame, str(index + 1), (point[0] - 5, point[1] + 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 2)
