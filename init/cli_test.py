"""
Test CLI presentation helpers.

This module verifies terminal rendering contracts that should remain portable
across basic terminal environments.
"""

from __future__ import annotations

import init.cli as cli


def test_spinner_frames_are_ascii_single_width() -> None:
    """Keep loading indicators compatible with basic terminals."""
    assert cli.Spinner.spinner_frames
    for spinner_frame in cli.Spinner.spinner_frames:
        assert spinner_frame.isascii()
        assert len(spinner_frame) == 1


def test_spinner_instances_use_ascii_frames() -> None:
    """Initialise spinners with the portable frame set."""
    spinner = cli.Spinner("Loading.")

    assert spinner.frames == cli.Spinner.spinner_frames
