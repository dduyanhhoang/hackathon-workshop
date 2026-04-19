"""
Provide CLI presentation helpers for initalisation workflows.

This module centralises logger configuration, spinner rendering, ANSI styling,
and status emitters used by the repository entrypoint.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from collections.abc import Callable
from typing import Literal

LOGGER = logging.getLogger("initalisation")
"""Logger used for user-facing initalisation status output."""


class TerminalStyle:
    """
    Provide ANSI escape sequences for terminal status output.

    Attributes:
        reset: Reset terminal formatting.
        blue: Blue colour used for stage labels.
        green: Green colour used for success labels.
        yellow: Yellow colour used for warning labels.
        red: Red colour used for error labels.
        cyan: Cyan colour used for skip labels and spinner frames.
    """

    reset = "\033[0m"
    """Reset terminal formatting."""

    blue = "\033[34m"
    """Blue colour used for stage labels."""

    green = "\033[32m"
    """Green colour used for success labels."""

    yellow = "\033[33m"
    """Yellow colour used for warning labels."""

    red = "\033[31m"
    """Red colour used for error labels."""

    cyan = "\033[36m"
    """Cyan colour used for skip labels and spinner frames."""


class Spinner:
    """
    Render a lightweight spinner in interactive terminals.

    Attributes:
        spinner_frames: Ordered Unicode spinner frame characters.
        message: Text rendered next to the spinner frame.
        enabled: Whether stderr is interactive and can render frames.
        frames: Ordered spinner frame characters for this terminal.
        stop_event: Event signalling the renderer thread to stop.
        thread: Renderer thread handle when spinner is active.
    """

    spinner_frames = ("◜", "◠", "◝", "◞", "◡", "◟")
    """Ordered Unicode spinner frames for loading states."""

    def __init__(self, message: str):
        """
        Initialise spinner state for Unicode spinner rendering.

        Args:
            message: Text shown beside the spinner while an action runs.
        """
        self.message = message
        self.enabled = sys.stderr.isatty()
        self.frames = self.spinner_frames
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None

    def __enter__(self) -> Spinner:
        """
        Start spinner rendering when stderr is interactive.

        Returns:
            The spinner instance for context-manager chaining.
        """
        if not self.enabled:
            return self
        self.thread = threading.Thread(target=self._render, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_details: object) -> Literal[False]:
        """
        Stop spinner rendering and clear the terminal line.

        Args:
            *_details: Context-manager exception details, ignored here.

        Returns:
            False so exceptions, if any, propagate to the caller.
        """
        if not self.enabled:
            return False
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join()
        # Pad a little extra so stale spinner glyphs are cleared reliably.
        padding_length = len(self.message) + 8
        sys.stderr.write(f"\r{' ' * padding_length}\r")
        sys.stderr.flush()
        return False

    def _render(self):
        """Render spinner frames until the stop event is set."""
        frame_index = 0
        while not self.stop_event.is_set():
            current_frame = self.frames[frame_index % len(self.frames)]
            styled_frame = style_text(current_frame, TerminalStyle.cyan)
            sys.stderr.write(f"\r{styled_frame} {self.message}")
            sys.stderr.flush()
            time.sleep(0.1)
            frame_index += 1


def configure_logging():
    """Configure logger output for user-facing stage and status messages."""
    logging_handler = logging.StreamHandler(sys.stderr)
    logging_handler.setFormatter(logging.Formatter("%(message)s"))
    LOGGER.handlers.clear()
    LOGGER.addHandler(logging_handler)
    LOGGER.setLevel(logging.INFO)
    LOGGER.propagate = False


def style_text(text_value: str, colour_code: str) -> str:
    """
    Apply an ANSI colour code when stderr is interactive.

    Args:
        text_value: Source text to style.
        colour_code: ANSI colour escape sequence prefix.

    Returns:
        Styled text for interactive terminals, otherwise unmodified text.
    """
    if not sys.stderr.isatty():
        return text_value
    return f"{colour_code}{text_value}{TerminalStyle.reset}"


def emit_stage(stage_number: int, total_stages: int, message: str):
    """
    Emit a stage banner with ordered progress numbering.

    Args:
        stage_number: One-based stage index for display.
        total_stages: Total stage count shown in the stage prefix.
        message: Stage description shown to the user.
    """
    stage_prefix = style_text(
        f"[{stage_number}/{total_stages}]", TerminalStyle.blue
    )
    LOGGER.info("%s %s", stage_prefix, message)


def emit_success(message: str):
    """
    Emit a success status line.

    Args:
        message: Success message shown to the user.
    """
    label = style_text("OK", TerminalStyle.green)
    LOGGER.info("%s %s", label, message)


def emit_warning(message: str):
    """
    Emit a warning status line.

    Args:
        message: Warning message shown to the user.
    """
    label = style_text("WARN", TerminalStyle.yellow)
    LOGGER.warning("%s %s", label, message)


def emit_skip(message: str):
    """
    Emit a skip status line.

    Args:
        message: Skip rationale shown to the user.
    """
    label = style_text("SKIP", TerminalStyle.cyan)
    LOGGER.info("%s %s", label, message)


def emit_error(message: str):
    """
    Emit an error status line.

    Args:
        message: Error message shown to the user.
    """
    label = style_text("ERROR", TerminalStyle.red)
    LOGGER.error("%s %s", label, message)


def with_spinner[ActionResult](
    message: str, action: Callable[[], ActionResult]
) -> ActionResult:
    """
    Execute an action while rendering a spinner in interactive terminals.

    Args:
        message: Text shown beside the spinner while the action runs.
        action: Zero-argument callable to execute.

    Returns:
        The value returned by `action`.
    """
    with Spinner(message):
        return action()
