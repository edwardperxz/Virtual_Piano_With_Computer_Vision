"""Guided webcam test that measures presses, chords and false positives.

Run with:  python tools/usability_test.py [--camera N]
ENTER starts a phase, N moves on after an OK result, Q quits.
"""

import argparse
import time

import cv2

from virtual_piano.camera import open_camera
from virtual_piano.engine import PianoEngine
from virtual_piano.piano import PianoSurface
from virtual_piano.vision import HandDetector, draw_skeleton

WINDOW = "Virtual Piano - Usability Test"
PHASE_SECONDS = 5.0
PHASES = [
    ("1 finger", "Strike one key and lift.", 1),
    ("2 fingers", "Strike two keys at the same time.", 2),
    ("3 fingers", "Strike a three-note chord.", 3),
    ("Held chord", "Hold a three-note chord for one second.", 3),
    ("No false positives", "Glide over the keys without striking.", 0),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int)
    args = parser.parse_args()

    capture, _ = open_camera(args.camera)
    ok, frame = capture.read()
    if not ok:
        raise SystemExit("Camera returned no frames")
    frame = cv2.flip(frame, 1)
    size = (frame.shape[1], frame.shape[0])
    surface = PianoSurface.auto_from_frames([frame]) or PianoSurface.default(*size)
    detector, engine = HandDetector(), PianoEngine()

    phase, presses, peak, started = 0, 0, 0, False
    phase_started = time.monotonic()
    message = "Press ENTER to start the phase. Q quits."
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            now = time.monotonic()
            result = engine.process(detector.detect(frame), surface, size, now, playing=started)
            presses += sum(e.kind == "press" for e in result.events)
            peak = max(peak, len(engine.pressed_notes))
            surface.draw(frame, engine.pressed_notes)
            draw_skeleton(frame, result.hands.values())

            if started and now - phase_started > PHASE_SECONDS:
                expected = PHASES[phase][2]
                passed = peak >= expected if expected else presses == 0
                message = "OK - press N to continue" if passed else "FAIL - press ENTER to retry"
                started = False

            name, hint, expected = PHASES[phase]
            cv2.rectangle(frame, (18, 18), (frame.shape[1] - 18, 160), (18, 23, 30), -1)
            lines = [f"Phase {phase + 1}/{len(PHASES)}: {name} - {hint}",
                     f"Presses {presses} | Max simultaneous {peak} | Expected {expected}", message]
            for i, line in enumerate(lines):
                cv2.putText(frame, line, (32, 52 + 40 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                            (235, 235, 235), 1, cv2.LINE_AA)
            cv2.imshow(WINDOW, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if not started and key == ord("n") and message.startswith("OK"):
                phase += 1
                if phase == len(PHASES):
                    print("All phases passed.")
                    break
                message = "Press ENTER to start the phase."
            elif not started and key == 13:
                engine.release_all()
                presses, peak, started = 0, 0, True
                phase_started = time.monotonic()
                message = "Running..."
    finally:
        capture.release()
        detector.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
