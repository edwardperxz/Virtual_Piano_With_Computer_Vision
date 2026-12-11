# Contributing

Thanks for helping improve Virtual Piano!

1. Fork the repository and create a branch from `main`.
2. Install the development dependencies: `pip install -e ".[dev]"`.
3. Make your change. Keep camera, window and audio code out of `engine.py`,
   `touch.py`, `piano.py` and friends so they stay unit-testable.
4. Add or update tests in `tests/` and run `pytest` and `ruff check .`.
5. If you changed detection behaviour, run `python tools/usability_test.py`
   with a real webcam and mention the results in your pull request.
6. Open a pull request describing what changed and why.

## Reporting bugs

Please include your OS, Python version, camera model, the output of
`virtual-piano --list-cameras` and, if possible, the log from
`virtual-piano -v`.
