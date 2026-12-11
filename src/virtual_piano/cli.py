"""Command-line entry point: ``virtual-piano`` or ``python -m virtual_piano``."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from . import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="virtual-piano",
        description="Play a full 88-key piano on your desk using a webcam and hand tracking.",
    )
    camera = parser.add_argument_group("camera")
    camera.add_argument("-c", "--camera", type=int, metavar="N", help="camera index (default: 0)")
    camera.add_argument("--camera-name", metavar="TEXT",
                        help="pick the first camera whose name contains TEXT (Windows, needs pygrabber)")
    camera.add_argument("--list-cameras", action="store_true", help="list cameras and exit")
    camera.add_argument("--resolution", default="1280x720", metavar="WxH",
                        help="requested capture size (default: 1280x720)")
    camera.add_argument("--no-mirror", action="store_true", help="do not mirror the image")

    play = parser.add_argument_group("playing")
    play.add_argument("--volume", type=int, default=100, metavar="PCT", help="master volume 0-200")
    play.add_argument("--sounds", type=Path, metavar="DIR",
                      help="folder with note samples named like C4.mp3 / F#3.wav")
    play.add_argument("--accurate", action="store_true",
                      help="use the full hand model (more precise, needs a faster CPU)")

    calib = parser.add_argument_group("calibration")
    calib.add_argument("--calibration", type=Path, metavar="FILE", help="calibration file location")
    calib.add_argument("--use-saved", action="store_true",
                       help="start from the saved calibration instead of auto-detecting the desk")

    parser.add_argument("--fullscreen", action="store_true", help="start in fullscreen")
    parser.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def parse_resolution(value: str) -> tuple[int, int]:
    try:
        width, height = (int(part) for part in value.lower().split("x"))
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"invalid resolution '{value}', use WIDTHxHEIGHT") from error
    if width <= 0 or height <= 0:
        raise argparse.ArgumentTypeError("resolution must be positive")
    return width, height


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s %(message)s")
    logging.getLogger("comtypes").setLevel(logging.WARNING)

    if args.list_cameras:
        from .camera import list_cameras

        cameras = list_cameras()
        if not cameras:
            print("No cameras found.")
            return 1
        for index, name in cameras:
            print(f"{index}: {name}")
        return 0

    try:
        width, height = parse_resolution(args.resolution)
    except argparse.ArgumentTypeError as error:
        parser.error(str(error))

    from .app import PianoApp, Settings

    settings = Settings(
        camera_index=args.camera,
        camera_name=args.camera_name,
        width=width,
        height=height,
        mirror=not args.no_mirror,
        fullscreen=args.fullscreen,
        volume=max(0, min(200, args.volume)),
        model_complexity=1 if args.accurate else 0,
        calibration_path=args.calibration,
        use_saved_calibration=args.use_saved,
        sound_dir=args.sounds,
    )
    try:
        PianoApp(settings).run()
    except RuntimeError as error:
        logging.error("%s", error)
        return 1
    except KeyboardInterrupt:
        pass
    return 0
