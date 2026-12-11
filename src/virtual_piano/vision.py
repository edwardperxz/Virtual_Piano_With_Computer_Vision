"""MediaPipe hand detection and drawing helpers."""

from __future__ import annotations

import cv2
import numpy as np

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
    (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17),
    (17, 18), (18, 19), (19, 20),
)
FINGER_TIPS = (4, 8, 12, 16, 20)


class HandDetector:
    """Thin wrapper around MediaPipe Hands that returns plain numpy landmarks."""

    def __init__(self, inference_size=(640, 360), model_complexity: int = 0,
                 confidence: float = 0.8, max_hands: int = 2):
        import mediapipe as mp

        self.inference_size = inference_size
        self._clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            min_detection_confidence=confidence,
            min_tracking_confidence=confidence,
            model_complexity=model_complexity,
        )

    def _prepare(self, frame):
        """Downscale and boost local contrast; the displayed frame is untouched."""
        small = cv2.resize(frame, self.inference_size, interpolation=cv2.INTER_AREA)
        lightness, a, b = cv2.split(cv2.cvtColor(small, cv2.COLOR_BGR2LAB))
        return cv2.cvtColor(cv2.merge((self._clahe.apply(lightness), a, b)), cv2.COLOR_LAB2RGB)

    def detect(self, frame) -> list[tuple[str, np.ndarray]]:
        results = self._hands.process(self._prepare(frame))
        hands = []
        if results.multi_hand_landmarks and results.multi_handedness:
            labels_seen = set()
            for landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                label = handedness.classification[0].label
                if label in labels_seen:  # two hands labelled alike: keep ids unique
                    label = f"{label}-2"
                labels_seen.add(label)
                hands.append((label, np.float32([(p.x, p.y, p.z) for p in landmarks.landmark])))
        return hands

    def close(self) -> None:
        self._hands.close()


def _pixels(landmarks, width, height):
    return [(int(x * width), int(y * height)) for x, y in landmarks[:, :2]]


def restore_hands(frame, camera_frame, hands) -> None:
    """Paint the real hands back over the piano overlay so they look in front of it."""
    height, width = frame.shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    for landmarks in hands:
        points = _pixels(landmarks, width, height)
        cv2.fillConvexPoly(mask, np.int32([points[i] for i in (0, 1, 5, 9, 13, 17)]), 255)
        scale = np.hypot(points[9][0] - points[0][0], points[9][1] - points[0][1])
        thickness = max(8, int(scale * 0.24))
        for start, end in HAND_CONNECTIONS:
            cv2.line(mask, points[start], points[end], 255, thickness, cv2.LINE_AA)
        for tip in FINGER_TIPS:
            cv2.circle(mask, points[tip], thickness // 2 + 3, 255, -1, cv2.LINE_AA)
    frame[mask > 0] = camera_frame[mask > 0]


def draw_skeleton(frame, hands) -> None:
    height, width = frame.shape[:2]
    for landmarks in hands:
        points = _pixels(landmarks, width, height)
        for start, end in HAND_CONNECTIONS:
            cv2.line(frame, points[start], points[end], (190, 170, 130), 1, cv2.LINE_AA)
        for point in points:
            cv2.circle(frame, point, 2, (220, 210, 175), -1, cv2.LINE_AA)
