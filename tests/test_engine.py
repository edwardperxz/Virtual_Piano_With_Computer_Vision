import numpy as np

from virtual_piano.engine import PianoEngine, strike_velocity
from virtual_piano.piano import PianoSurface

SIZE = (1280, 720)


def make_hand(tip_y, flex=0.0):
    """Synthetic open hand, index fingertip at normalised (0.5, tip_y)."""
    lm = np.zeros((21, 3), dtype=np.float32)
    lm[0] = (0.5, 0.25, 0.0)
    for f, x in enumerate((0.40, 0.45, 0.50, 0.55, 0.60)):
        mcp, pip, dip, tip = 1 + 4 * f, 2 + 4 * f, 3 + 4 * f, 4 + 4 * f
        lm[mcp] = (x, 0.35, 0.0)
        lm[pip] = (x, 0.42, 0.0)
        lm[dip] = (x + flex, 0.47, 0.0)
        lm[tip] = (x + flex * 2, 0.52, 0.0)
    lm[8] = (0.45, tip_y, 0.0)
    return lm


def test_no_events_without_hands():
    engine = PianoEngine()
    surface = PianoSurface.default(*SIZE)
    result = engine.process([], surface, SIZE, 0.0)
    assert result.events == [] and engine.pressed_notes == set()


def test_hovering_hand_does_not_play():
    engine = PianoEngine()
    surface = PianoSurface.default(*SIZE)
    for i in range(30):
        result = engine.process([("Right", make_hand(0.6))], surface, SIZE, i / 30)
        assert not result.events


def test_strike_then_lift_plays_and_releases():
    engine = PianoEngine()
    surface = PianoSurface.default(*SIZE)
    t = 0.0
    for _ in range(10):  # settle baselines
        engine.process([("Right", make_hand(0.27))], surface, SIZE, t)
        t += 1 / 30
    events = []
    for y in np.linspace(0.27, 0.36, 6):  # quick downward strike near the front edge
        events += engine.process([("Right", make_hand(float(y)))], surface, SIZE, t).events
        t += 1 / 30
    presses = [e for e in events if e.kind == "press"]
    assert len(presses) >= 1
    note = presses[0].note
    assert 0.25 <= presses[0].velocity <= 1.0
    for _ in range(20):  # hand leaves the camera view
        events += engine.process([], surface, SIZE, t).events
        t += 1 / 30
    assert any(e.kind == "release" and e.note == note for e in events)
    assert engine.pressed_notes == set()


def test_release_all_clears_everything():
    engine = PianoEngine()
    engine.note_holders = {"C4": {("Right", 1)}, "E4": {("Left", 2)}}
    events = engine.release_all().events
    assert {e.note for e in events} == {"C4", "E4"}
    assert engine.pressed_notes == set()


def test_strike_velocity_range():
    assert strike_velocity(0) == 0.25
    assert strike_velocity(10_000) == 1.0
