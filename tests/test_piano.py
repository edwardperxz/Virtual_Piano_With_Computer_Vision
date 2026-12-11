import numpy as np
import pytest

from virtual_piano.piano import PianoSurface, all_piano_notes, midi_to_note, note_to_midi

CORNERS = [(100, 200), (1180, 200), (1180, 650), (100, 650)]


def test_note_midi_roundtrip():
    assert note_to_midi("A0") == 21
    assert note_to_midi("C4") == 60
    assert note_to_midi("F#3") == 54
    for midi in range(21, 109):
        assert note_to_midi(midi_to_note(midi)) == midi


def test_full_keyboard():
    notes = all_piano_notes()
    assert len(notes) == 88 and notes[0] == "A0" and notes[-1] == "C8"
    surface = PianoSurface(CORNERS)
    assert len(surface.keys) == 52 and len(surface.black_keys) == 36
    assert sorted(surface.notes(), key=note_to_midi) == notes


def test_corner_order_is_normalised():
    shuffled = [CORNERS[2], CORNERS[0], CORNERS[3], CORNERS[1]]
    assert np.allclose(PianoSurface(shuffled).corners, np.float32(CORNERS))


def test_hit_test_white_and_black_keys():
    s = PianoSurface(CORNERS)
    white = s.width / 52
    # Middle of the first white key near the player: A0
    assert s.hit_test_local(white * 0.5, s.height * 0.9) == "A0"
    # Boundary between A0 and B0 at the back: A#0 (black key)
    assert s.hit_test_local(white, s.height * 0.2) == "A#0"
    # Same x near the front lands on a white key, not the black one
    assert s.hit_test_local(white * 0.9, s.height * 0.9) == "A0"
    assert s.hit_test_local(-5, 10) is None
    assert s.hit_test_local(s.width - 0.1, s.height * 0.9) == "C8"


def test_image_and_surface_mapping_are_inverse():
    s = PianoSurface(CORNERS)
    for point in [(300, 300), (640, 425), (1000, 600)]:
        back = s.image_point(s.map_point(point))
        assert abs(back[0] - point[0]) <= 1 and abs(back[1] - point[1]) <= 1


@pytest.mark.parametrize("reverse", [True, False])
def test_save_and_load_rescales(tmp_path, reverse):
    path = tmp_path / "sub" / "calibration.json"
    s = PianoSurface(CORNERS, reverse_depth=reverse)
    s.save(path, 1280, 720)
    loaded = PianoSurface.load(path, 2560, 1440)
    assert loaded.reverse_depth == reverse
    assert np.allclose(loaded.corners, s.corners * 2, atol=0.1)


def test_load_missing_or_broken_returns_none(tmp_path):
    assert PianoSurface.load(tmp_path / "nope.json", 640, 480) is None
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert PianoSurface.load(bad, 640, 480) is None


def test_auto_from_desk_finds_edge():
    frame = np.full((720, 1280, 3), 40, dtype=np.uint8)
    frame[:520] = 170  # bright desk above a dark floor -> strong edge at y=520
    corners = PianoSurface.auto_from_desk(frame)
    assert corners is not None
    bottom_y = max(y for _, y in corners)
    assert 500 <= bottom_y <= 540


def test_auto_from_desk_blank_frame():
    assert PianoSurface.auto_from_desk(np.zeros((480, 640, 3), dtype=np.uint8)) is None
