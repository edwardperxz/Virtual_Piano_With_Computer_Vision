"""Geometric cues (relative depth and flexion) that reveal a finger pressing down."""

import math

import numpy as np

FINGER_JOINTS = {
    0: (4, 3, 2),
    1: (8, 6, 5),
    2: (12, 10, 9),
    3: (16, 14, 13),
    4: (20, 18, 17),
}


def finger_is_ambiguous(landmarks, finger_index, hand_scale):
    """Reject collapsed finger geometry without penalizing normal close chords."""
    tip_index, pip_index, mcp_index = FINGER_JOINTS[finger_index]
    tip = np.asarray(landmarks[tip_index, :2])
    pip = np.asarray(landmarks[pip_index, :2])
    mcp = np.asarray(landmarks[mcp_index, :2])
    if np.linalg.norm(tip - pip) < max(0.012, hand_scale * 0.10):
        return True
    return np.linalg.norm(pip - mcp) < max(0.012, hand_scale * 0.12)


def _joint_angle(first, middle, last):
    first_vector = np.asarray(first[:2]) - np.asarray(middle[:2])
    last_vector = np.asarray(last[:2]) - np.asarray(middle[:2])
    denominator = np.linalg.norm(first_vector) * np.linalg.norm(last_vector)
    if denominator < 1e-6:
        return math.pi
    cosine = np.clip(np.dot(first_vector, last_vector) / denominator, -1.0, 1.0)
    return math.acos(cosine)


def finger_depth_features(landmarks, finger_index, palm_depth, hand_scale):
    """Return ``(relative_z, flexion)`` for one finger; both grow while pressing."""
    tip_index, pip_index, mcp_index = FINGER_JOINTS[finger_index]
    tip = landmarks[tip_index]
    flexion = 1.0 - _joint_angle(landmarks[mcp_index], landmarks[pip_index], tip) / math.pi
    relative_z = (float(tip[2]) - palm_depth) / max(hand_scale, 0.08)
    return relative_z, flexion
