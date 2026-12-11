import argparse

import pytest

from virtual_piano.cli import build_parser, parse_resolution


def test_parse_resolution():
    assert parse_resolution("1920x1080") == (1920, 1080)
    with pytest.raises(argparse.ArgumentTypeError):
        parse_resolution("big")


def test_defaults():
    args = build_parser().parse_args([])
    assert args.camera is None and args.volume == 100 and not args.use_saved
