import time

import numpy as np

from virtual_piano.finger_depth import finger_depth_features, finger_is_ambiguous
from virtual_piano.hand_filter import HandLandmarkFilter
from virtual_piano.touch import new_touch_state, update_touch_state


def test_horizontal_pass_does_not_press():
    state = new_touch_state(0.0)
    for i in range(5):
        assert update_touch_state(state, "C4", i * 0.016, 0.0, 0.0, 0.0, 0.016, False) != ("press", "C4")


def test_single_noisy_depth_cue_does_not_press():
    state = new_touch_state(0.0)
    actions = [update_touch_state(state, "C4", i * 0.016, 35.0, d, 0.0, 0.016, False)
               for i, d in enumerate((0.0, 0.02, 0.0, 0.02, 0.0))]
    assert ("press", "C4") not in actions


def test_depth_gated_strike_presses_once():
    state = new_touch_state(0.0)
    actions = [update_touch_state(state, "C4", i * 0.016, s, 0.02, 0.06, 0.016, True)
               for i, s in enumerate((0.0, 40.0, 40.0, 40.0, 40.0, 0.0))]
    assert actions.count(("press", "C4")) == 1


def test_leaving_key_releases_note():
    state = new_touch_state(0.0)
    for i in range(4):
        update_touch_state(state, "C4", i * 0.016, 40.0, 0.02, 0.06, 0.016, True)
    assert state["pressed"]
    assert update_touch_state(state, None, 0.2, 0.0, 0.0, 0.0, 0.016) == ("release", "C4")


def test_sliding_to_other_key_releases_old_note():
    state = new_touch_state(0.0)
    for i in range(4):
        update_touch_state(state, "C4", i * 0.016, 40.0, 0.02, 0.06, 0.016, True)
    assert update_touch_state(state, "D4", 0.1, 0.0, 0.0, 0.0, 0.016) == ("release", "C4")


def test_landmark_filter_preserves_fast_motion():
    f = HandLandmarkFilter()
    first = np.zeros((21, 3), dtype=np.float32)
    small = first.copy()
    small[:, 0] = 0.01
    large = small.copy()
    large[:, 0] = 0.20
    f.update("Right", first)
    assert f.update("Right", small)[0, 0] < 0.01
    assert f.update("Right", large)[0, 0] > 0.10


def test_landmark_filter_forgets_lost_hand_after_grace():
    f = HandLandmarkFilter()
    f.update("Right", np.zeros((21, 3)))
    f.remove_missing(set(), now=0.0)
    assert "Right" in f.landmarks
    f.remove_missing(set(), now=1.0)
    assert "Right" not in f.landmarks


def test_depth_features_are_finite():
    lm = np.zeros((21, 3), dtype=np.float32)
    lm[6] = (0.0, 0.1, 0.0)
    lm[8] = (0.0, 0.2, 0.02)
    relative_z, flexion = finger_depth_features(lm, 1, 0.0, 0.1)
    assert np.isfinite(relative_z) and np.isfinite(flexion)


def test_collapsed_finger_geometry_is_rejected():
    lm = np.zeros((21, 3), dtype=np.float32)
    lm[6] = (0.0, 0.05, 0.0)
    lm[8] = (0.0, 0.051, 0.0)
    assert finger_is_ambiguous(lm, 1, 0.1)


def test_close_extended_fingers_are_allowed_for_chords():
    lm = np.zeros((21, 3), dtype=np.float32)
    lm[6], lm[8] = (0.00, 0.05, 0.0), (0.00, 0.12, 0.0)
    lm[9], lm[10], lm[12] = (0.04, 0.0, 0.0), (0.04, 0.05, 0.0), (0.04, 0.12, 0.0)
    assert not finger_is_ambiguous(lm, 1, 0.1)
    assert not finger_is_ambiguous(lm, 2, 0.1)


def test_filter_throughput():
    f = HandLandmarkFilter()
    lm = np.zeros((21, 3), dtype=np.float32)
    started = time.perf_counter()
    for _ in range(5000):
        f.update("Right", lm)
    assert time.perf_counter() - started < 1.0
