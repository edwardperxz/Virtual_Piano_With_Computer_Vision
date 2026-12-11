"""Cross-platform webcam discovery and configuration."""

from __future__ import annotations

import logging
import sys

import cv2

log = logging.getLogger(__name__)


def _backend() -> int:
    if sys.platform.startswith("win"):
        return cv2.CAP_DSHOW  # fast start-up and MJPG support on Windows
    if sys.platform == "darwin":
        return cv2.CAP_AVFOUNDATION
    return cv2.CAP_ANY


def device_names() -> list[str]:
    """Return camera names in index order when the platform exposes them."""
    if sys.platform.startswith("win"):
        try:
            from pygrabber.dshow_graph import FilterGraph
        except ImportError:
            return []
        try:
            return list(FilterGraph().get_input_devices())
        except Exception:  # COM failures should never prevent the app from starting
            return []
    return []


def list_cameras(max_index: int = 6) -> list[tuple[int, str]]:
    """Probe camera indices and return ``(index, name)`` for the ones that open."""
    names = device_names()
    if names:
        return list(enumerate(names))
    found = []
    for index in range(max_index):
        capture = cv2.VideoCapture(index, _backend())
        if capture.isOpened():
            found.append((index, f"Camera {index}"))
        capture.release()
    return found


def resolve_index(index: int | None, name: str | None) -> tuple[int, str]:
    """Pick a camera index from an explicit index, a name fragment, or the default (0)."""
    names = device_names()
    if name:
        for candidate_index, candidate in enumerate(names):
            if name.lower() in candidate.lower():
                return candidate_index, candidate
        available = ", ".join(names) or "unknown (install pygrabber on Windows to match by name)"
        raise RuntimeError(f"No camera matches '{name}'. Available: {available}")
    index = 0 if index is None else index
    label = names[index] if index < len(names) else f"Camera {index}"
    return index, label


def open_camera(index: int | None = None, name: str | None = None,
                width: int = 1280, height: int = 720, fps: int = 30) -> tuple[cv2.VideoCapture, str]:
    """Open and configure a camera, returning the capture and a display label."""
    index, label = resolve_index(index, name)
    capture = cv2.VideoCapture(index, _backend())
    if not capture.isOpened():
        capture = cv2.VideoCapture(index)  # retry with OpenCV's default backend
    if not capture.isOpened():
        raise RuntimeError(f"Could not open camera {index} ({label}). "
                           "Try --list-cameras and pass --camera N.")

    capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    capture.set(cv2.CAP_PROP_FPS, fps)
    # MJPG must be requested *after* the size on DirectShow, otherwise the driver
    # silently falls back to uncompressed YUY2 at a fraction of the frame rate.
    capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # always process the freshest frame
    capture.set(cv2.CAP_PROP_AUTOFOCUS, 1)
    actual = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    log.info("Using %s (index %d) at %dx%d", label, index, *actual)
    return capture, label


class FrameGrabber:
    """Reads frames on a background thread so capture overlaps with processing.

    ``read()`` returns the newest frame not yet consumed, waiting for one if needed.
    """

    def __init__(self, capture: cv2.VideoCapture):
        import threading

        self.capture = capture
        self._frame = None
        self._fresh = threading.Condition()
        self._running = True
        self._failures = 0
        self._thread = threading.Thread(target=self._loop, name="camera", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while self._running:
            ok, frame = self.capture.read()
            with self._fresh:
                if ok and frame is not None:
                    self._frame, self._failures = frame, 0
                else:
                    self._failures += 1
                self._fresh.notify_all()

    def read(self, timeout: float = 2.0):
        with self._fresh:
            if self._frame is None:
                self._fresh.wait_for(lambda: self._frame is not None or not self._running, timeout)
            frame, self._frame = self._frame, None
        return frame

    def release(self) -> None:
        self._running = False
        self._thread.join(timeout=1.0)
        self.capture.release()
