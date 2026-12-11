# Virtual Piano with Computer Vision 🎹

Play a **full 88-key piano on any desk** using nothing but a webcam. The app
detects your desk, projects an augmented-reality keyboard onto it and tracks
all ten fingers with [MediaPipe](https://developers.google.com/mediapipe):
strike down over a key and it plays — louder the faster you strike, with real
chords.


## Features

- **Full 88-key keyboard** (A0–C8), black keys included, mapped in real
  millimetres and projected with a perspective transform.
- **Automatic desk detection** on every launch, with a drag-the-corners
  calibration that you can save.
- **Strike detection, not hovering**: combines motion in the piano plane with
  fingertip depth and finger flexion, so gliding over the keys stays silent.
- **Velocity-sensitive, polyphonic sound** with low-latency audio, a sustain
  pedal and natural damping when you lift a finger.
- **Any webcam, any OS**: choose a camera by index or by name.
- Smooth, jitter-free tracking with brief occlusion tolerance.

## Requirements

- Python **3.9 – 3.12** (MediaPipe's `solutions` API is not available for 3.13 yet)
- A webcam looking at your desk from the front, with your hands and the front
  edge of the desk in view
- Windows, macOS or Linux

## Installation

```bash
git clone https://github.com/edwardperxz/Virtual_Piano_With_Computer_Vision.git
cd Virtual_Piano_With_Computer_Vision
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -e .
```

## Usage

```bash
virtual-piano                     # default camera
virtual-piano --list-cameras      # see what is available
virtual-piano --camera 1          # pick by index
virtual-piano --camera-name logi  # pick by name (Windows)
```

`python -m virtual_piano` works too. Useful options:

| Option | Description |
| --- | --- |
| `--resolution 1920x1080` | Capture size (default `1280x720`) |
| `--accurate` | Full hand model: more precise, needs a faster CPU |
| `--use-saved` | Start from your saved calibration instead of auto-detecting |
| `--volume 150` | Master volume, 0–200 % (soft-limited above 100 %) |
| `--sounds DIR` | Your own samples named like `C4.mp3`, `F#3.wav` |
| `--no-mirror` | Disable the mirror view |
| `--fullscreen` | Start fullscreen |

Run `virtual-piano --help` for the full list.

### Controls

| Key | Action |
| --- | --- |
| `H` | Show / hide help |
| `C` | Enter / leave calibration |
| `A` | Auto-detect the desk edge |
| `S` | Save calibration (while calibrating) |
| `R` | Reset layout (while calibrating) |
| `O` | Flip the keyboard to the other side |
| `P` / `Space` | Sustain pedal |
| `+` / `-` | Volume |
| `K` | Toggle the hand skeleton |
| `F` | Fullscreen |
| `Q` / `Esc` | Quit |

### Calibration tips

1. The keyboard is placed automatically along the front edge of your desk. The
   bright line marked **FRONT** is the side you sit on — press `O` if it is
   reversed.
2. To adjust it, press `C`, drag the four orange corners so they cover a real
   area of about 123 × 30 cm on the desk, then press `S`.
3. Calibration is stored per user (`%APPDATA%\virtual-piano` on Windows,
   `~/Library/Application Support/virtual-piano` on macOS,
   `~/.config/virtual-piano` on Linux) and is rescaled if you change resolution.
4. Good, even lighting makes a big difference to tracking quality and frame
   rate.

## How it works

1. **Capture** – frames are read on a background thread (MJPG, minimal
   buffering) so the camera never stalls processing.
2. **Desk detection** – Canny + Hough lines find the dominant front edge; a
   quadrilateral on the desk plane anchors the keyboard model.
3. **Hand tracking** – MediaPipe runs on a downscaled, contrast-enhanced copy
   of the frame. All 21 landmarks are smoothed adaptively: jitter is filtered,
   fast strikes pass through.
4. **Strike detection** – each fingertip is mapped into keyboard millimetres. A
   press requires travel toward the keys for several frames plus a depth or
   flexion cue relative to a per-finger hover baseline, so passing horizontally
   across keys does not trigger them.
5. **Sound** – ten recorded piano samples are pitch-shifted to cover all 88
   keys and played through a low-latency, 32-channel mixer.

## Project layout

```
src/virtual_piano/
  app.py           interactive application (window, HUD, input)
  cli.py           command-line interface
  camera.py        camera discovery and threaded capture
  vision.py        MediaPipe wrapper and hand drawing
  engine.py        landmarks -> press/release events (no I/O, testable)
  touch.py         per-finger strike state machine
  finger_depth.py  depth and flexion cues
  hand_filter.py   adaptive landmark smoothing
  piano.py         88-key model, perspective mapping, desk detection
  audio.py         sample loading, pitch shifting, playback
  assets/sounds/   piano samples
tests/             unit tests (no camera required)
tools/usability_test.py  guided webcam test for presses, chords and false positives
```

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check .
python tools/usability_test.py   # manual test with a real webcam
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## Troubleshooting

- **Black window / camera not found** – run `virtual-piano --list-cameras` and
  pass `--camera N`. Close other apps using the camera.
- **Low FPS** – lower the resolution (`--resolution 960x540`), improve lighting,
  and avoid `--accurate` on slower machines. The FPS indicator turns red below 20.
- **Notes trigger by themselves / do not trigger** – recalibrate (`C`), make sure
  the FRONT line is on your side (`O`) and that the whole hand is visible.
- **`mediapipe` fails to install** – use Python 3.12 or earlier.

## License

[MIT](LICENSE)
