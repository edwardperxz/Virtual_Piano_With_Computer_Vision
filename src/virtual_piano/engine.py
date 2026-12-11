"""Turns hand landmarks into press/release events on a :class:`PianoSurface`.

This module is free of camera, window and audio code so it can be reused by
the app, the manual usability test and unit tests.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .finger_depth import finger_depth_features, finger_is_ambiguous
from .hand_filter import LOSS_GRACE_SECONDS, HandLandmarkFilter
from .touch import new_touch_state, update_touch_state

FINGER_TIPS = (4, 8, 12, 16, 20)
PALM_LANDMARKS = (0, 5, 9, 13, 17)
BASELINE_FOLLOW_SPEED = 10.0  # mm/s: below this the finger counts as hovering
CONTACT_ZONE_RATIO = 0.68


def smooth_position(current, previous):
    if previous is None:
        return current
    distance = np.hypot(current[0] - previous[0], current[1] - previous[1])
    alpha = 0.84 if distance > 28 else 0.52
    return tuple(alpha * value + (1 - alpha) * old for value, old in zip(current, previous))


def strike_velocity(toward_speed: float) -> float:
    """Map strike speed (mm/s in the piano plane) to a 0.25..1.0 loudness."""
    return min(1.0, max(0.25, toward_speed / 180.0))


@dataclass
class NoteEvent:
    kind: str  # "press" or "release"
    note: str
    finger: tuple
    velocity: float = 0.0


@dataclass
class Fingertip:
    position: tuple
    note: str | None
    pressed: bool


@dataclass
class FrameResult:
    events: list[NoteEvent] = field(default_factory=list)
    fingertips: list[Fingertip] = field(default_factory=list)
    hands: dict = field(default_factory=dict)  # hand id -> filtered (21, 3) landmarks


class PianoEngine:
    def __init__(self):
        self.hand_filter = HandLandmarkFilter()
        self.finger_states: dict[tuple, dict] = {}
        self.note_holders: dict[str, set] = {}

    @property
    def pressed_notes(self) -> set[str]:
        return set(self.note_holders)

    def _press(self, note, finger, velocity, result):
        first = note not in self.note_holders
        self.note_holders.setdefault(note, set()).add(finger)
        if first:
            result.events.append(NoteEvent("press", note, finger, velocity))

    def _release(self, note, finger, result):
        holders = self.note_holders.get(note)
        if holders is None:
            return
        holders.discard(finger)
        if not holders:  # a shared note sounds until its last finger leaves
            del self.note_holders[note]
            result.events.append(NoteEvent("release", note, finger))

    def release_all(self) -> FrameResult:
        result = FrameResult()
        for note, holders in list(self.note_holders.items()):
            for finger in list(holders):
                self._release(note, finger, result)
        for state in self.finger_states.values():
            state.update(pressed=False, note=None)
        return result

    def process(self, hands, surface, frame_size, now: float, playing: bool = True) -> FrameResult:
        """Process one frame.

        ``hands`` is a list of ``(hand_id, landmarks)`` with 21 normalised
        ``(x, y, z)`` MediaPipe landmarks each. ``frame_size`` is ``(width, height)``.
        """
        width, height = frame_size
        result = FrameResult()
        seen = set()
        claimed = set()

        for hand_id, raw in hands:
            landmarks = self.hand_filter.update(hand_id, raw)
            result.hands[hand_id] = landmarks
            palm_depth = float(np.mean(landmarks[list(PALM_LANDMARKS), 2]))
            hand_scale = max(0.08, float(np.hypot(*(landmarks[9, :2] - landmarks[0, :2]))))

            for finger_index, tip in enumerate(FINGER_TIPS):
                finger = (hand_id, finger_index)
                seen.add(finger)
                state = self.finger_states.setdefault(finger, new_touch_state(now))
                state["missing_since"] = None
                point = smooth_position((landmarks[tip, 0] * width, landmarks[tip, 1] * height),
                                        state["position"])
                local_x, local_y = surface.interaction_point(point)

                elapsed = max(1 / 60, now - state["previous_time"])
                previous = state["local_position"]
                if previous is None:
                    toward_speed = 0.0
                else:
                    # Positive when the tip moves down the image, i.e. into the desk plane.
                    travel = local_y - previous[1]
                    toward_speed = (-travel if surface.reverse_depth else travel) / elapsed

                depth, flexion = finger_depth_features(landmarks, finger_index, palm_depth, hand_scale)
                ambiguous = finger_is_ambiguous(landmarks, finger_index, hand_scale)
                # Freeze the hover baseline while approaching, otherwise it follows
                # the gesture and cancels the depth signal.
                follow = abs(toward_speed) < BASELINE_FOLLOW_SPEED and not state["depth_active"]
                for key, value in (("depth_baseline", depth), ("flexion_baseline", flexion)):
                    if state[key] is None:
                        state[key] = value
                    elif follow:
                        state[key] = 0.92 * state[key] + 0.08 * value

                note = None
                if playing and not ambiguous:
                    note = surface.hit_test_local(local_x, local_y)
                    if note in claimed:
                        note = None
                    elif note is not None:
                        claimed.add(note)
                in_contact = not ambiguous and local_y / surface.height >= CONTACT_ZONE_RATIO

                action, action_note = update_touch_state(
                    state, note, now, toward_speed,
                    depth - state["depth_baseline"], flexion - state["flexion_baseline"],
                    elapsed, in_contact,
                )
                if action == "press":
                    self._press(action_note, finger, strike_velocity(toward_speed), result)
                elif action == "release":
                    self._release(action_note, finger, result)

                state["position"] = point
                state["local_position"] = (local_x, local_y)
                state["previous_time"] = now
                result.fingertips.append(Fingertip(point, note, state["pressed"]))

        self.hand_filter.remove_missing({hand_id for hand_id, _ in hands}, now)
        for finger in set(self.finger_states) - seen:
            state = self.finger_states[finger]
            if state.get("missing_since") is None:
                state["missing_since"] = now
            elif now - state["missing_since"] > LOSS_GRACE_SECONDS:
                del self.finger_states[finger]
                if state["pressed"]:
                    self._release(state["note"], finger, result)
        return result
