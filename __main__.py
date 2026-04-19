"""
Orchestrate workshop initalisation from the repository entrypoint command.

This module coordinates path resolution, preflight checks, virtual environment
setup, dependency fetch, `ipyflow` kernel preparation, and Notebook 7 handoff
for the `python .` workflow.
"""

from __future__ import annotations

import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import init
from init import cli

TARGET_PYTHON_VERSION = "3.14.3"
"""Minimum interpreter version for workshop initalisation."""

INSTALL_TIMEOUT_SECONDS = 600
"""Dependency installation timeout in seconds."""

IPYFLOW_KERNEL_TIMEOUT_SECONDS = 120
"""ipyflow kernel installation timeout in seconds."""

COMPATIBILITY_TIMEOUT_SECONDS = 120
"""Compatibility check timeout in seconds."""

NOTEBOOK_TRUST_TIMEOUT_SECONDS = 60
"""Notebook trust timeout in seconds."""

PACKAGE_INDEX_TIMEOUT_SECONDS = 3
"""Package-index network probe timeout in seconds."""

MINIMUM_FREE_DISK_BYTES = 512 * 1024 * 1024
"""Minimum free disk space required before initalisation."""

NOTEBOOK_HOST = "127.0.0.1"
"""Local host interface for the Notebook server."""

NOTEBOOK_PORT = 8888
"""Default local port for the Notebook server."""

NOTEBOOK_CHECKPOINTS_PATH = Path(".cache/jupyter/checkpoints")
"""Relative directory used for Jupyter file checkpoints."""

JUPYTER_CONFIG_DIRECTORY_PATH = Path(".config/jupyter")
"""Relative directory containing project-scoped Jupyter configuration."""

JUPYTER_NOTEBOOK_CONFIG_FILE_PATH = Path(".config/jupyter/config.py")
"""Relative path to the repository-scoped Notebook configuration file."""

JUPYTER_CUSTOM_CSS_PATH = Path(".config/jupyter/custom/custom.css")
"""Relative path to Notebook custom CSS branding."""

NOTEBOOK_FONTS_DIRECTORY_PATH = Path("notebooks/assets/fonts")
"""Relative directory containing bundled workshop fonts."""

JUPYTERLAB_SETTINGS_DIRECTORY_PATH = Path(".cache/jupyter/lab/user-settings")
"""Relative directory used for deterministic JupyterLab settings state."""

JUPYTERLAB_WORKSPACES_DIRECTORY_PATH = Path(".cache/jupyter/lab/workspaces")
"""Relative directory used for deterministic JupyterLab workspace state."""

TOTAL_STAGES = 6
"""Total number of staged status banners in initalisation."""


@dataclass(frozen=True)
class RuntimePaths:
    """
    Store resolved paths used throughout orchestration.

    Attributes:
        context: Core resolved context shared across orchestration stages.
        jupyter_config_directory: Project-scoped Jupyter config directory.
        jupyter_notebook_config_file: Notebook configuration file used at launch.
        jupyter_custom_css_file: Custom CSS file loaded by Notebook.
        notebook_fonts_directory: Bundled workshop font directory.
        jupyterlab_settings_directory: Repo-local JupyterLab user settings path.
        jupyterlab_workspaces_directory: Repo-local JupyterLab workspaces path.
    """

    context: init.Context
    """Core resolved context shared across orchestration stages."""

    jupyter_config_directory: Path
    """Project-scoped Jupyter config directory."""

    jupyter_notebook_config_file: Path
    """Notebook configuration file used at launch."""

    jupyter_custom_css_file: Path
    """Custom CSS file loaded by Notebook."""

    notebook_fonts_directory: Path
    """Bundled workshop font directory."""

    jupyterlab_settings_directory: Path
    """Repository-local JupyterLab user settings path."""

    jupyterlab_workspaces_directory: Path
    """Repository-local JupyterLab workspaces path."""


def message_for_init_error(error: init.InitalisationError) -> str:
    """
    Map semantic `init/__init__.py` errors to user-facing terminal messages.

    Args:
        error: Semantic initalisation error raised by `init/__init__.py`.

    Returns:
        User-facing message for terminal output.
    """
    match error:
        case init.VirtualEnvironmentCreationFailed():
            return "Failed to create the local virtual environment."
        case init.DependencyInstallationFailed():
            return (
                "Dependency installation failed and the virtual environment was "
                "deleted."
            )
        case init.DependencyInstallationTimedOut():
            return (
                "Dependency installation timed out and the virtual environment was "
                "deleted."
            )
        case init.IpyflowKernelInstallationFailed():
            return "Failed to install the ipyflow kernel specification."
        case init.IpyflowKernelInstallationTimedOut():
            return "Installing the ipyflow kernel specification timed out."
        case init.CompatibilityCheckFailed():
            return "Compatibility check failed for the current Python runtime."
        case init.CompatibilityCheckTimedOut():
            return "Compatibility check timed out before completion."
        case _:
            return f"Unexpected initalisation failure: {type(error).__name__}"


def resolve_runtime_paths() -> RuntimePaths:
    """
    Resolve required runtime paths and validate required files exist.

    Returns:
        Resolved runtime paths used by orchestration.

    Raises:
        RuntimeError: One or more required project files are missing.
    """
    repository_root = Path(__file__).resolve().parent
    requirements_file = (
        repository_root / ".config" / "requirements.txt"
    ).resolve()
    notebook_index_file = (
        repository_root / "notebooks" / "QWorld Hackathon Workshop.ipynb"
    ).resolve()
    jupyter_config_directory = (
        repository_root / JUPYTER_CONFIG_DIRECTORY_PATH
    ).resolve()
    jupyter_notebook_config_file = (
        repository_root / JUPYTER_NOTEBOOK_CONFIG_FILE_PATH
    ).resolve()
    jupyter_custom_css_file = (
        repository_root / JUPYTER_CUSTOM_CSS_PATH
    ).resolve()
    notebook_fonts_directory = (
        repository_root / NOTEBOOK_FONTS_DIRECTORY_PATH
    ).resolve()
    jupyterlab_settings_directory = (
        repository_root / JUPYTERLAB_SETTINGS_DIRECTORY_PATH
    ).resolve()
    jupyterlab_workspaces_directory = (
        repository_root / JUPYTERLAB_WORKSPACES_DIRECTORY_PATH
    ).resolve()

    required_files = (
        requirements_file,
        notebook_index_file,
        jupyter_notebook_config_file,
        jupyter_custom_css_file,
    )
    missing_files = [path for path in required_files if not path.is_file()]
    if missing_files:
        missing_files_message = ", ".join(str(path) for path in missing_files)
        raise RuntimeError(
            "Required project files are missing: "
            f"{missing_files_message}. "
            "Restore the files, then run `python .` again."
        )

    venv_directory = (repository_root / ".venv").resolve()
    venv_python_executable = (
        init.python_path_windows(venv_directory)
        if os.name == "nt"
        else init.python_path_posix(venv_directory)
    )

    context = init.Context(
        root=repository_root,
        venv_directory=venv_directory,
        venv_python=venv_python_executable,
        requirements_file=requirements_file,
        notebook_index_file=notebook_index_file,
    )
    return RuntimePaths(
        context=context,
        jupyter_config_directory=jupyter_config_directory,
        jupyter_notebook_config_file=jupyter_notebook_config_file,
        jupyter_custom_css_file=jupyter_custom_css_file,
        notebook_fonts_directory=notebook_fonts_directory,
        jupyterlab_settings_directory=jupyterlab_settings_directory,
        jupyterlab_workspaces_directory=jupyterlab_workspaces_directory,
    )


def find_existing_parent(path_value: Path) -> Path:
    """
    Return the nearest existing parent directory for a target path.

    Args:
        path_value: Target path that may not yet exist.

    Returns:
        Nearest existing parent path.
    """
    candidate_path = path_value
    # Walk upwards until a concrete path exists, because `os.access` needs one.
    while not candidate_path.exists():
        candidate_path = candidate_path.parent
    return candidate_path


def ensure_writable(path_value: Path):
    """
    Validate that the target path is writable by the current process.

    Args:
        path_value: Target path whose nearest existing parent is checked.

    Raises:
        RuntimeError: The target path is not writable.
    """
    existing_parent = find_existing_parent(path_value)
    if os.access(existing_parent, os.W_OK):
        return
    raise RuntimeError(
        f"Path is not writable: {existing_parent}. "
        "Update permissions, then run `python .` again."
    )


def run_preflight_checks(runtime_paths: RuntimePaths):
    """
    Run preflight checks for files, permissions, and available disk.

    Args:
        runtime_paths: Resolved runtime paths for the current run.

    Raises:
        RuntimeError: Any preflight requirement is not satisfied.
    """
    context = runtime_paths.context
    required_files = (
        context.requirements_file,
        context.notebook_index_file,
        runtime_paths.jupyter_notebook_config_file,
        runtime_paths.jupyter_custom_css_file,
    )
    for required_file in required_files:
        if required_file.is_file():
            continue
        raise RuntimeError(
            f"Missing required file: {required_file}. "
            "Restore the file, then run `python .` again."
        )

    if not runtime_paths.notebook_fonts_directory.is_dir():
        raise RuntimeError(
            "Missing required directory: "
            f"{runtime_paths.notebook_fonts_directory}. "
            "Restore the files, then run `python .` again."
        )
    if not any(runtime_paths.notebook_fonts_directory.iterdir()):
        raise RuntimeError(
            "Bundled font directory is empty: "
            f"{runtime_paths.notebook_fonts_directory}. "
            "Restore the files, then run `python .` again."
        )

    writable_paths = (
        context.root,
        context.venv_directory.parent,
        runtime_paths.jupyterlab_settings_directory.parent,
        runtime_paths.jupyterlab_workspaces_directory.parent,
        context.root / NOTEBOOK_CHECKPOINTS_PATH,
    )
    for writable_path in writable_paths:
        ensure_writable(writable_path)

    free_disk_bytes = shutil.disk_usage(context.root).free
    if free_disk_bytes < MINIMUM_FREE_DISK_BYTES:
        raise RuntimeError(
            "Insufficient disk space for initalisation. "
            f"Required: {MINIMUM_FREE_DISK_BYTES} bytes, "
            f"available: {free_disk_bytes} bytes."
        )


def check_package_index_reachability():
    """
    Perform a quick reachability check against the package index.

    Raises:
        RuntimeError: The package index cannot be reached.
    """
    try:
        with socket.create_connection(
            ("pypi.org", 443), timeout=PACKAGE_INDEX_TIMEOUT_SECONDS
        ):
            return
    except OSError as error:
        raise RuntimeError(
            "Cannot reach the package index at pypi.org:443. "
            "Check your network connection, then rerun `python .`."
        ) from error


def current_python_version() -> str:
    """
    Return the current interpreter version string.

    Returns:
        Version string in `major.minor.patch` format.
    """
    return ".".join(str(value) for value in sys.version_info[:3])


def python_version_tuple(version: str) -> tuple[int, int, int]:
    """
    Parse a `major.minor.patch` Python version string.

    Args:
        version: Python version string.

    Returns:
        Three-part integer version tuple.
    """
    major, minor, patch = version.split(".", maxsplit=2)
    return int(major), int(minor), int(patch)


def python_version_supported(version: str) -> bool:
    """
    Check whether a Python version satisfies the workshop runtime floor.

    Args:
        version: Python version string.

    Returns:
        Whether the version is at least the configured target version.
    """
    return python_version_tuple(version) >= python_version_tuple(
        TARGET_PYTHON_VERSION
    )


def is_headless_environment() -> bool:
    """
    Detect whether browser auto-open should be treated as unavailable.

    Returns:
        True when no suitable GUI session appears available, otherwise False.
    """
    if os.name == "nt":
        return False
    if sys.platform == "darwin":
        # SSH sessions on macOS are treated as headless for browser auto-open.
        return bool(os.environ.get("SSH_CONNECTION"))
    return not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def notebook_url_for(context: init.Context) -> str:
    """
    Construct the local Notebook URL for the entrypoint notebook.

    Args:
        context: Runtime context containing root and notebook path.

    Returns:
        Copyable local URL for opening the notebook directly.
    """
    relative_path = context.notebook_index_file.relative_to(context.root)
    quoted_path = quote(relative_path.as_posix())
    return f"http://{NOTEBOOK_HOST}:{NOTEBOOK_PORT}/notebooks/{quoted_path}"


def emit_url_guidance(notebook_url: str):
    """
    Emit manual URL guidance when browser auto-open is unavailable.

    Args:
        notebook_url: Copyable local Notebook URL.
    """
    cli.LOGGER.warning("Notebook URL: %s", notebook_url)
    cli.LOGGER.warning(
        "Next step: copy the URL above and open it in your browser."
    )


def try_open_browser_after_delay(notebook_url: str, delay_seconds: float):
    """
    Attempt to open a browser after a short startup delay.

    Args:
        notebook_url: Local Notebook URL to open.
        delay_seconds: Delay before attempting browser open.
    """
    # Delay prevents a race where Notebook is not yet listening.
    time.sleep(delay_seconds)
    try:
        open_succeeded = webbrowser.open(notebook_url, new=2)
    except webbrowser.Error:
        open_succeeded = False
    if open_succeeded:
        return
    cli.emit_warning("Browser auto-open failed.")
    emit_url_guidance(notebook_url)


def launch_notebook_server(runtime_paths: RuntimePaths):
    """
    Launch Notebook 7 and manage browser handoff behaviour.

    Args:
        runtime_paths: Resolved runtime paths for the current run.

    Raises:
        RuntimeError: Notebook startup fails or exits unexpectedly.
        KeyboardInterrupt: Propagated after forwarding interrupt to server.
    """
    context = runtime_paths.context
    ensure_notebook_runtime_directories(runtime_paths)
    process_environment = notebook_process_environment(runtime_paths)
    notebook_url = notebook_url_for(context)
    command_arguments = [
        str(context.venv_python),
        "-m",
        "notebook",
        f"--config={runtime_paths.jupyter_notebook_config_file}",
    ]

    browser_thread: threading.Thread | None = None
    if is_headless_environment():
        cli.emit_warning(
            "GUI environment not detected. Browser auto-open is skipped."
        )
        emit_url_guidance(notebook_url)
    else:
        browser_thread = threading.Thread(
            target=try_open_browser_after_delay,
            args=(notebook_url, 2.0),
            daemon=True,
        )
        browser_thread.start()

    try:
        process = subprocess.Popen(
            command_arguments, cwd=context.root, env=process_environment
        )
    except OSError as error:
        raise RuntimeError(
            "Failed to start Notebook 7. "
            "Verify the environment, then rerun `python .`."
        ) from error

    try:
        process.wait()
    except KeyboardInterrupt as error:
        # Forward SIGINT so Notebook performs its normal graceful shutdown.
        process.send_signal(signal.SIGINT)
        process.wait()
        raise error

    if browser_thread is not None:
        browser_thread.join(timeout=0.1)

    if process.returncode == 0:
        return
    raise RuntimeError(
        f"Notebook 7 exited unexpectedly with status {process.returncode}."
    )


def emit_resolved_paths(runtime_paths: RuntimePaths):
    """
    Emit a resolved path summary before notebook handoff.

    Args:
        runtime_paths: Resolved runtime paths for the current run.
    """
    context = runtime_paths.context
    cli.LOGGER.info(
        "Resolved virtual environment: %s", context.venv_directory.resolve()
    )
    cli.LOGGER.info(
        "Resolved requirements file: %s", context.requirements_file.resolve()
    )
    cli.LOGGER.info(
        "Resolved notebook path: %s", context.notebook_index_file.resolve()
    )
    cli.LOGGER.info(
        "Resolved Jupyter config directory: %s",
        runtime_paths.jupyter_config_directory.resolve(),
    )
    cli.LOGGER.info(
        "Resolved Jupyter Notebook config file: %s",
        runtime_paths.jupyter_notebook_config_file.resolve(),
    )
    cli.LOGGER.info(
        "Resolved branding CSS file: %s",
        runtime_paths.jupyter_custom_css_file.resolve(),
    )
    cli.LOGGER.info(
        "Resolved bundled fonts directory: %s",
        runtime_paths.notebook_fonts_directory.resolve(),
    )
    cli.LOGGER.info(
        "Resolved JupyterLab settings directory: %s",
        runtime_paths.jupyterlab_settings_directory.resolve(),
    )
    cli.LOGGER.info(
        "Resolved JupyterLab workspaces directory: %s",
        runtime_paths.jupyterlab_workspaces_directory.resolve(),
    )


def ensure_notebook_runtime_directories(runtime_paths: RuntimePaths):
    """
    Create repo-local Jupyter runtime directories before server launch.

    Args:
        runtime_paths: Resolved runtime paths for the current run.
    """
    checkpoints_directory = (
        runtime_paths.context.root / NOTEBOOK_CHECKPOINTS_PATH
    )
    required_directories = (
        runtime_paths.jupyterlab_settings_directory,
        runtime_paths.jupyterlab_workspaces_directory,
        checkpoints_directory,
    )
    for required_directory in required_directories:
        required_directory.mkdir(parents=True, exist_ok=True)


def notebook_process_environment(runtime_paths: RuntimePaths) -> dict[str, str]:
    """
    Compose environment variables for the Notebook subprocess.

    Args:
        runtime_paths: Resolved runtime paths for the current run.

    Returns:
        Environment map for Notebook subprocess execution.
    """
    process_environment = os.environ.copy()
    process_environment.update(
        {
            "JUPYTER_CONFIG_DIR": str(runtime_paths.jupyter_config_directory),
            "JUPYTERLAB_SETTINGS_DIR": str(
                runtime_paths.jupyterlab_settings_directory
            ),
            "JUPYTERLAB_WORKSPACES_DIR": str(
                runtime_paths.jupyterlab_workspaces_directory
            ),
        }
    )
    repository_root = runtime_paths.context.root
    notebooks_directory = repository_root / "notebooks"
    qbronze_directory = notebooks_directory / "qbronze"
    python_path_prefixes = [
        str(notebooks_directory / "qcobalt"),
        str(qbronze_directory),
        str(qbronze_directory / "math"),
        str(qbronze_directory / "quantum-with-qiskit"),
        str(qbronze_directory / "include"),
        str(qbronze_directory / "qworld" / "include"),
        str(repository_root),
    ]
    existing_python_path = process_environment.get("PYTHONPATH")
    if existing_python_path:
        python_path_prefixes.append(existing_python_path)
    process_environment["PYTHONPATH"] = os.pathsep.join(python_path_prefixes)
    return process_environment


def notebook_trust_targets(runtime_paths: RuntimePaths) -> tuple[Path, ...]:
    """
    Resolve notebook paths that should be trusted for this user profile.

    Args:
        runtime_paths: Resolved runtime paths for the current run.

    Returns:
        Tuple of notebook paths to trust.
    """
    context = runtime_paths.context
    notebooks_root_directory = context.root / "notebooks"
    all_notebook_paths = tuple(
        path
        for path in sorted(notebooks_root_directory.rglob("*.ipynb"))
        if ".ipynb_checkpoints" not in path.parts
    )
    if all_notebook_paths:
        return all_notebook_paths
    return (context.notebook_index_file,)


def run_initialisation(
    runtime_paths: RuntimePaths, interpreter_path: Path
) -> init.InitalisationResult:
    """
    Run initalisation and map outcomes to the exit-code contract.

    Args:
        runtime_paths: Resolved runtime paths for the current run.
        interpreter_path: Interpreter used to create the local environment.

    Returns:
        Terminal result with exit code and user-facing message.
    """
    context = runtime_paths.context
    created_virtual_environment_this_run = False
    installation_completed = False
    notebook_handoff_started = False

    try:
        cli.emit_stage(1, TOTAL_STAGES, "Run preflight checks.")
        run_preflight_checks(runtime_paths)
        cli.emit_success("Preflight checks passed.")

        cli.emit_stage(2, TOTAL_STAGES, "Ensure local virtual environment.")
        created_virtual_environment_this_run = bool(
            cli.with_spinner(
                "Ensuring virtual environment.",
                lambda: init.ensure_virtual_environment(
                    context, interpreter_path=interpreter_path
                ),
            )
        )
        if created_virtual_environment_this_run:
            cli.emit_success("Created `.venv` for this run.")
        else:
            cli.emit_skip(
                "Using existing `.venv`; installation stages will be skipped."
            )

        cli.emit_stage(3, TOTAL_STAGES, "Check package-index reachability.")
        if created_virtual_environment_this_run:
            cli.with_spinner(
                "Checking package-index reachability.",
                check_package_index_reachability,
            )
            cli.emit_success("Package index is reachable.")
        else:
            cli.emit_skip(
                "Skipped package-index check because install is skipped."
            )

        cli.emit_stage(4, TOTAL_STAGES, "Install pinned dependencies.")
        if created_virtual_environment_this_run:
            cli.with_spinner(
                "Installing dependencies.",
                lambda: init.fetch_dependencies(
                    context, timeout_seconds=INSTALL_TIMEOUT_SECONDS
                ),
            )
            installation_completed = True
            cli.emit_success("Dependencies installed successfully.")
        else:
            installation_completed = True
            cli.emit_skip(
                "Skipped dependency install because `.venv` already exists."
            )

        cli.emit_stage(
            5,
            TOTAL_STAGES,
            "Ensure ipyflow kernel and validate runtime compatibility.",
        )
        cli.with_spinner(
            "Installing ipyflow kernel.",
            lambda: init.ensure_ipyflow_kernel(
                context, timeout_seconds=IPYFLOW_KERNEL_TIMEOUT_SECONDS
            ),
        )
        cli.emit_success("ipyflow kernel is configured.")

        detected_python_version = current_python_version()
        if python_version_supported(detected_python_version):
            cli.emit_success(f"Python {detected_python_version} detected.")
        else:
            cli.emit_warning(
                f"Python {detected_python_version} detected. "
                f"Minimum supported version is {TARGET_PYTHON_VERSION}."
            )
        cli.emit_skip(
            "Runtime QCobalt compatibility smoke checks are disabled. "
            "Run `mise test` to validate compatibility."
        )

        trust_target_paths = notebook_trust_targets(runtime_paths)
        try:
            init.ensure_notebook_trust(
                context,
                notebook_paths=trust_target_paths,
                timeout_seconds=NOTEBOOK_TRUST_TIMEOUT_SECONDS,
            )
        except init.NotebookTrustFailed, init.NotebookTrustTimedOut:
            cli.emit_warning(
                "Notebook trust step failed. "
                "You may see a one-time Jupyter trust warning."
            )

        cli.emit_stage(6, TOTAL_STAGES, "Launch Notebook 7.")
        emit_resolved_paths(runtime_paths)
        cli.emit_success("Handing off to Notebook 7.")
        notebook_handoff_started = True
        launch_notebook_server(runtime_paths)
        return init.InitalisationResult(
            exit_code=0, message="Notebook 7 launched successfully."
        )
    except KeyboardInterrupt:
        init.cleanup(
            context,
            created_virtual_environment_this_run=created_virtual_environment_this_run,
            installation_completed=installation_completed,
        )
        if notebook_handoff_started:
            return init.InitalisationResult(
                exit_code=0, message="Notebook session ended by user."
            )
        return init.InitalisationResult(
            exit_code=130, message="Initalisation interrupted by user."
        )
    except RuntimeError as error:
        return init.InitalisationResult(exit_code=1, message=str(error))
    except init.InitalisationError as error:
        return init.InitalisationResult(
            exit_code=1, message=message_for_init_error(error)
        )
    except Exception as error:
        return init.InitalisationResult(
            exit_code=1, message=f"Unexpected initalisation failure: {error}"
        )


def main() -> int:
    """
    Run orchestration and return a process exit code.

    Returns:
        Process exit code for the invoking shell.
    """
    cli.configure_logging()
    try:
        runtime_paths = resolve_runtime_paths()
    except RuntimeError as error:
        cli.emit_error(str(error))
        return 1

    result = run_initialisation(
        runtime_paths, interpreter_path=Path(sys.executable)
    )
    if result.exit_code == 0:
        cli.emit_success(result.message)
    elif result.exit_code == 130:
        cli.emit_warning(result.message)
    else:
        cli.emit_error(result.message)
    return result.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
