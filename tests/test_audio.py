import os

import numpy as np
import pytest

from virtual_piano.audio import default_sound_dir, soft_limit, transpose


def test_bundled_samples_present():
    names = {p.stem for p in default_sound_dir().glob("*.mp3")}
    assert {"C4", "A4", "E5"} <= names


def test_transpose_octave_halves_length():
    samples = np.random.default_rng(0).normal(size=(1000, 2)).astype(np.float32)
    assert abs(len(transpose(samples, 12)) - 500) <= 1
    assert abs(len(transpose(samples, -12)) - 2000) <= 1


def test_soft_limit_never_clips():
    loud = np.full(100, 32767, dtype=np.float32)
    out = soft_limit(loud, 2.0)
    assert out.dtype == np.int16 and out.max() <= 32767
    assert soft_limit(np.zeros(10), 1.0).max() == 0


def test_player_loads_all_88_notes():
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    pygame = pytest.importorskip("pygame")
    from virtual_piano.audio import SoundPlayer
    from virtual_piano.piano import all_piano_notes

    try:
        player = SoundPlayer(all_piano_notes())
    except pygame.error as error:
        pytest.skip(f"no audio device: {error}")
    try:
        assert len(player.samples) == 88
        player.set_master_volume(250)
        assert player.volume_percent == 200
        player.play_note("C4", 0.5)
        player.release_note("C4")
        player.release_note("A0")  # never played: must be a no-op
    finally:
        player.close()
