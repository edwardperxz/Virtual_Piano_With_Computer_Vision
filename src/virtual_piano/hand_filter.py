"""Adaptive temporal smoothing for MediaPipe hand landmarks."""

from __future__ import annotations

import time

import numpy as np

LOSS_GRACE_SECONDS = 0.18


class HandLandmarkFilter:
    """Stabilize all 21 hand landmarks while preserving quick movements.

    Small displacements (jitter) are smoothed heavily; large ones (real motion)
    pass through almost unchanged so strikes are not delayed.
    """

    def __init__(self, fast_threshold: float = 0.035, slow_alpha: float = 0.48,
                 fast_alpha: float = 0.82):
        self.fast_threshold = fast_threshold
        self.slow_alpha = slow_alpha
        self.fast_alpha = fast_alpha
        self.landmarks: dict[object, np.ndarray] = {}
        self.missing_since: dict[object, float] = {}

    def update(self, hand_id, raw_landmarks) -> np.ndarray:
        current = np.asarray(raw_landmarks, dtype=np.float32)
        self.missing_since.pop(hand_id, None)
        previous = self.landmarks.get(hand_id)
        if previous is None:
            self.landmarks[hand_id] = current
            return current

        displacement = np.linalg.norm(current[:, :2] - previous[:, :2], axis=1)
        alpha = np.where(displacement > self.fast_threshold, self.fast_alpha, self.slow_alpha)
        filtered = previous + alpha.astype(np.float32)[:, None] * (current - previous)
        self.landmarks[hand_id] = filtered
        return filtered

    def remove_missing(self, visible_ids, now: float | None = None) -> None:
        """Forget hands that have been out of view for longer than the grace period."""
        now = time.monotonic() if now is None else now
        for hand_id in set(self.landmarks) - set(visible_ids):
            missing_since = self.missing_since.setdefault(hand_id, now)
            if now - missing_since > LOSS_GRACE_SECONDS:
                del self.landmarks[hand_id]
                del self.missing_since[hand_id]
