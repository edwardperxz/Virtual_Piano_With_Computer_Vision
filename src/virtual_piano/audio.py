"""Low-latency piano sample playback with pitch-shifting for missing notes."""

from __future__ import annotations

import logging
from importlib import resources
from pathlib import Path

import numpy as np

from .piano import note_to_midi

log = logging.getLogger(__name__)

SAMPLE_RATE = 44100
BUFFER_SIZE = 256  # small buffer = low latency between strike and sound
CHANNELS = 32  # enough for two hands of chords plus decaying tails
RELEASE_FADE_MS = 280


def default_sound_dir() -> Path:
    return Path(str(resources.files("virtual_piano") / "assets" / "sounds"))


def transpose(samples: np.ndarray, semitones: float) -> np.ndarray:
    """Resample ``samples`` so they sound ``semitones`` higher (or lower)."""
    ratio = 2 ** (semitones / 12)
    positions = np.arange(0, len(samples), ratio, dtype=np.float64)
    indices = np.arange(len(samples), dtype=np.float64)
    if samples.ndim == 1:
        shifted = np.interp(positions, indices, samples)
    else:
        shifted = np.stack(
            [np.interp(positions, indices, samples[:, ch]) for ch in range(samples.shape[1])], axis=1
        )
    return shifted.astype(np.float32)


def soft_limit(samples: np.ndarray, gain: float) -> np.ndarray:
    """Apply gain with a tanh soft limiter so >100% volume never hard-clips."""
    normalized = np.asarray(samples, dtype=np.float32) / 32768.0
    limited = np.tanh(normalized * gain * 1.15) / np.tanh(1.15)
    return np.clip(limited * 32767.0, -32768, 32767).astype(np.int16)


class SoundPlayer:
    """Plays every requested note, synthesising missing pitches from the nearest sample."""

    def __init__(self, notes, sound_dir: Path | None = None):
        import pygame

        self._pygame = pygame
        pygame.mixer.pre_init(SAMPLE_RATE, -16, 2, BUFFER_SIZE)
        pygame.mixer.init()
        pygame.mixer.set_num_channels(CHANNELS)
        self.master_volume = 1.0
        self.samples: dict[str, np.ndarray] = {}
        self._sounds: dict[str, object] = {}
        self._channels: dict[str, object] = {}

        sound_dir = Path(sound_dir) if sound_dir else default_sound_dir()
        recorded = {}
        for path in sorted(sound_dir.glob("*")):
            if path.suffix.lower() not in {".mp3", ".wav", ".ogg"}:
                continue
            try:
                note_to_midi(path.stem)
                sound = pygame.mixer.Sound(str(path))
            except (ValueError, IndexError, pygame.error) as error:
                log.warning("Skipping %s: %s", path.name, error)
                continue
            recorded[path.stem] = pygame.sndarray.array(sound).astype(np.float32)
        if not recorded:
            raise RuntimeError(f"No piano samples found in {sound_dir}")

        for note in notes:
            if note in recorded:
                self.samples[note] = recorded[note]
                continue
            target = note_to_midi(note)
            source = min(recorded, key=lambda name: abs(note_to_midi(name) - target))
            self.samples[note] = transpose(recorded[source], target - note_to_midi(source))
        log.info("Loaded %d recorded samples, %d notes available", len(recorded), len(self.samples))

    def _sound(self, note):
        sound = self._sounds.get(note)
        if sound is None and note in self.samples:
            sound = self._pygame.sndarray.make_sound(soft_limit(self.samples[note], self.master_volume))
            self._sounds[note] = sound
        return sound

    def warm_up(self) -> None:
        """Build every Sound up front so the first strike has no extra latency."""
        for note in self.samples:
            self._sound(note)

    def set_master_volume(self, percent: float) -> None:
        """Set the master level between 0 and 200 percent."""
        self.master_volume = max(0.0, min(2.0, percent / 100.0))
        self._sounds.clear()  # rebuilt lazily at the new gain

    @property
    def volume_percent(self) -> int:
        return int(round(self.master_volume * 100))

    def play_note(self, note: str, velocity: float = 1.0) -> None:
        sound = self._sound(note)
        if sound is None:
            return
        self.release_note(note, fade_ms=40)  # re-striking a key restarts it cleanly
        channel = sound.play()
        if channel is not None:
            channel.set_volume(max(0.0, min(1.0, velocity)))
            self._channels[note] = (channel, sound)

    def release_note(self, note: str, fade_ms: int = RELEASE_FADE_MS) -> None:
        """Damp a note like a piano key returning to rest."""
        entry = self._channels.pop(note, None)
        if entry is None:
            return
        channel, sound = entry
        # The mixer may have recycled the channel for another note meanwhile.
        if channel.get_busy() and channel.get_sound() is sound:
            channel.fadeout(fade_ms)

    def close(self) -> None:
        self._pygame.mixer.quit()
