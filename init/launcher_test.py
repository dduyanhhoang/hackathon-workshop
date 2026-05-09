"""
Test Notebook launcher handoff behaviour.

This module verifies that the repository entrypoint waits for Notebook
readiness before browser handoff and fails when readiness never arrives.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

import init


def load_launcher_module() -> ModuleType:
    """Load the repository entrypoint as an importable test module."""
    launcher_path = Path(__file__).resolve().parents[1] / "__main__.py"
    spec = importlib.util.spec_from_file_location(
        "hackathon_workshop_launcher", launcher_path
    )
    if spec is None or spec.loader is None:
        raise AssertionError("Unable to load launcher module.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


launcher = load_launcher_module()


def create_runtime_paths(root: Path) -> object:
    """Create minimal runtime paths for launcher tests."""
    venv_directory = root / ".venv"
    return launcher.RuntimePaths(
        context=init.Context(
            root=root,
            venv_directory=venv_directory,
            venv_python=venv_directory / "bin" / "python",
            requirements_file=root / ".config" / "requirements.txt",
            notebook_index_file=root
            / "notebooks"
            / "QWorld Hackathon Workshop.ipynb",
        ),
        jupyter_config_directory=root / ".config" / "jupyter",
        jupyter_notebook_config_file=root / ".config" / "jupyter" / "config.py",
        jupyter_custom_css_file=root
        / ".config"
        / "jupyter"
        / "custom"
        / "custom.css",
        notebook_fonts_directory=root / "notebooks" / "assets" / "fonts",
        jupyterlab_settings_directory=root
        / ".cache"
        / "jupyter"
        / "lab"
        / "user-settings",
        jupyterlab_workspaces_directory=root
        / ".cache"
        / "jupyter"
        / "lab"
        / "workspaces",
    )


class FakeNotebookProcess:
    """Represent a Notebook subprocess without launching a real server."""

    def __init__(self) -> None:
        """Create a fake process with unfinished status."""
        self.returncode = None
        self.terminated = False
        self.killed = False
        self.wait_calls: list[float | None] = []

    def poll(self) -> int | None:
        """Return the current fake process status."""
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        """Mark the fake process as completed."""
        self.wait_calls.append(timeout)
        self.returncode = 0
        return self.returncode

    def terminate(self) -> None:
        """Record graceful termination."""
        self.terminated = True
        self.returncode = 0

    def kill(self) -> None:
        """Record forced termination."""
        self.killed = True
        self.returncode = 0

    def send_signal(self, signal_number: int) -> None:
        """Record interrupt forwarding as graceful termination."""
        self.terminated = True
        self.returncode = 0


def test_launch_notebook_server_opens_browser_after_readiness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Start Notebook, wait for readiness, then open the browser."""
    runtime_paths = create_runtime_paths(tmp_path)
    process = FakeNotebookProcess()
    events: list[str] = []

    def fake_popen(
        command_arguments: list[str], *, cwd: Path, env: dict[str, str]
    ) -> FakeNotebookProcess:
        events.append("popen")
        assert command_arguments == [
            str(runtime_paths.context.venv_python),
            "-m",
            "notebook",
            f"--config={runtime_paths.jupyter_notebook_config_file}",
            f"--ServerApp.ip={launcher.NOTEBOOK_HOST}",
            f"--ServerApp.port={launcher.NOTEBOOK_PORT}",
            f"--ServerApp.port_retries={launcher.NOTEBOOK_PORT_RETRIES}",
        ]
        return process

    def fake_wait_for_notebook_server(
        process_argument: FakeNotebookProcess,
        status_url: str,
        timeout: float,
    ) -> bool:
        assert process_argument is process
        events.append("ready")
        return True

    def fake_open(notebook_url: str, new: int) -> bool:
        events.append("open")
        return True

    monkeypatch.setattr(launcher, "is_headless_environment", lambda: False)
    monkeypatch.setattr(launcher, "notebook_port_is_available", lambda: True)
    monkeypatch.setattr(launcher.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(
        launcher, "wait_for_notebook_server", fake_wait_for_notebook_server
    )
    monkeypatch.setattr(launcher.webbrowser, "open", fake_open)

    launcher.launch_notebook_server(runtime_paths)

    assert events == ["popen", "ready", "open"]
    assert process.wait_calls == [None]


def test_launch_notebook_server_fails_when_status_never_responds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stop Notebook and fail when the status endpoint never responds."""
    runtime_paths = create_runtime_paths(tmp_path)
    process = FakeNotebookProcess()

    monkeypatch.setattr(launcher, "is_headless_environment", lambda: False)
    monkeypatch.setattr(launcher, "notebook_port_is_available", lambda: True)
    monkeypatch.setattr(
        launcher.subprocess,
        "Popen",
        lambda command_arguments, *, cwd, env: process,
    )
    monkeypatch.setattr(
        launcher, "wait_for_notebook_server", lambda *arguments: False
    )
    monkeypatch.setattr(
        launcher.webbrowser,
        "open",
        lambda *arguments: pytest.fail("Browser opened before readiness."),
    )

    with pytest.raises(RuntimeError, match="did not respond"):
        launcher.launch_notebook_server(runtime_paths)

    assert process.terminated is True
    assert process.killed is False


def test_launch_notebook_server_keeps_running_without_gui(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Keep Notebook running when there is no GUI browser handoff available."""
    runtime_paths = create_runtime_paths(tmp_path)
    process = FakeNotebookProcess()

    monkeypatch.setattr(launcher, "is_headless_environment", lambda: True)
    monkeypatch.setattr(
        launcher.subprocess,
        "Popen",
        lambda command_arguments, *, cwd, env: process,
    )
    monkeypatch.setattr(
        launcher, "wait_for_notebook_server", lambda *arguments: True
    )
    monkeypatch.setattr(
        launcher.webbrowser,
        "open",
        lambda *arguments: pytest.fail("Browser should not open."),
    )

    launcher.launch_notebook_server(runtime_paths)

    assert process.terminated is False
    assert process.wait_calls == [None]


def test_launch_notebook_server_keeps_running_when_browser_open_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Keep Notebook running when browser auto-open fails after readiness."""
    runtime_paths = create_runtime_paths(tmp_path)
    process = FakeNotebookProcess()

    monkeypatch.setattr(launcher, "is_headless_environment", lambda: False)
    monkeypatch.setattr(launcher, "notebook_port_is_available", lambda: True)
    monkeypatch.setattr(
        launcher.subprocess,
        "Popen",
        lambda command_arguments, *, cwd, env: process,
    )
    monkeypatch.setattr(
        launcher, "wait_for_notebook_server", lambda *arguments: True
    )
    monkeypatch.setattr(
        launcher.webbrowser,
        "open",
        lambda *arguments, **keywords: False,
    )

    launcher.launch_notebook_server(runtime_paths)

    assert process.terminated is False
    assert process.killed is False
    assert process.wait_calls == [None]


def test_launch_notebook_server_fails_when_notebook_port_is_occupied(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Fail before launch when another process is already on the port."""
    runtime_paths = create_runtime_paths(tmp_path)

    monkeypatch.setattr(launcher, "is_headless_environment", lambda: False)
    monkeypatch.setattr(launcher, "notebook_port_is_available", lambda: False)
    monkeypatch.setattr(
        launcher.subprocess,
        "Popen",
        lambda *arguments, **keywords: pytest.fail(
            "Notebook should not start."
        ),
    )

    with pytest.raises(RuntimeError, match=r"port .*already in use"):
        launcher.launch_notebook_server(runtime_paths)


def test_preflight_fails_early_for_unsupported_python_version(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Report the expected runtime floor before environment setup."""
    runtime_paths = create_runtime_paths(tmp_path)
    monkeypatch.setattr(launcher, "current_python_version", lambda: "3.13.13")

    with pytest.raises(
        RuntimeError, match=r"Minimum supported version is 3\.14\.3"
    ):
        launcher.run_preflight_checks(runtime_paths)
