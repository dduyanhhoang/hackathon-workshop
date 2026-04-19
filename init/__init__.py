"""
Define core initalisation domain models and execution primitives.

This module provides context and result types, domain exceptions, and the
subprocess-backed operations used by orchestration for environment creation,
dependency installation, kernel setup, compatibility checks, and cleanup.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


class InitalisationError(Exception):
    """Represent a semantic failure raised during initalisation primitives."""


class VirtualEnvironmentCreationFailed(InitalisationError):
    """Represent failure while creating the local virtual environment."""


class DependencyInstallationFailed(InitalisationError):
    """Represent a command failure during dependency installation."""


class DependencyInstallationTimedOut(InitalisationError):
    """Represent a timeout during dependency installation."""


class IpyflowKernelInstallationFailed(InitalisationError):
    """Represent a command failure during ipyflow kernel installation."""


class IpyflowKernelInstallationTimedOut(InitalisationError):
    """Represent a timeout during ipyflow kernel installation."""


class NotebookTrustFailed(InitalisationError):
    """Represent a command failure while trusting workshop notebooks."""


class NotebookTrustTimedOut(InitalisationError):
    """Represent a timeout while trusting workshop notebooks."""


class CompatibilityCheckFailed(InitalisationError):
    """Represent a command failure during runtime compatibility checks."""


class CompatibilityCheckTimedOut(InitalisationError):
    """Represent a timeout during runtime compatibility checks."""


COMPATIBILITY_CHECK_SCRIPT = """
import dimod
import dwave.samplers
import dwave.system
import dwave_networkx
import ipyflow
import matplotlib
import networkx
import numpy

bqm = dimod.BinaryQuadraticModel({"x": -1.0}, {}, 0.0, dimod.BINARY)
sampler = dwave.samplers.SimulatedAnnealingSampler()
sample_set = sampler.sample(bqm, num_reads=1)
if len(sample_set) == 0:
	raise RuntimeError("Simulated annealing smoke solve returned no samples.")
"""


@dataclass(frozen=True)
class Context:
    """
    Store resolved runtime paths shared across initalisation steps.

    Attributes:
        root: Project root directory used as subprocess working directory.
        venv_directory: Virtual environment directory path for the workshop.
        venv_python: Python executable path inside the virtual environment.
        requirements_file: Pinned requirements file used for installation.
        notebook_index_file: Notebook entrypoint file opened at handoff.
    """

    root: Path
    """Project root directory used as subprocess working directory."""

    venv_directory: Path
    """Virtual environment directory path for the workshop."""

    venv_python: Path
    """Python executable path inside the virtual environment."""

    requirements_file: Path
    """Pinned requirements file consumed during dependency installation."""

    notebook_index_file: Path
    """Notebook entrypoint file opened at server handoff."""


@dataclass(frozen=True)
class InitalisationResult:
    """
    Capture the terminal-facing result of an initalisation run.

    Attributes:
        exit_code: Process exit code returned to the invoking shell.
        message: Final user-facing status message for the run.
    """

    exit_code: int
    """Process exit code returned to the invoking shell."""

    message: str
    """Final user-facing status message for the run."""


def python_path_windows(venv_directory: Path) -> Path:
    """
    Resolve the Windows virtual-environment Python executable path.

    Args:
        venv_directory: Virtual environment directory root.

    Returns:
        Path to the Windows Python executable inside the environment.
    """
    return venv_directory / "Scripts" / "python.exe"


def python_path_posix(venv_directory: Path) -> Path:
    """
    Resolve the POSIX virtual-environment Python executable path.

    Args:
        venv_directory: Virtual environment directory root.

    Returns:
        Path to the POSIX Python executable inside the environment.
    """
    return venv_directory / "bin" / "python"


def ensure_virtual_environment(
    context: Context, interpreter_path: Path
) -> bool:
    """
    Ensure the local virtual environment exists.

    Args:
        context: Resolved runtime context for initalisation.
        interpreter_path: Interpreter used to create the environment.

    Returns:
        True if `.venv` was created during this run, otherwise False.

    Raises:
        VirtualEnvironmentCreationFailed: Virtual environment creation failed.
    """
    # Reuse an existing environment only when it still has a usable interpreter.
    if context.venv_directory.is_dir():
        if context.venv_python.is_file():
            return False
        # Remove a partial environment so the current run can rebuild it cleanly.
        shutil.rmtree(context.venv_directory)

    command_arguments = [
        str(interpreter_path),
        "-m",
        "venv",
        str(context.venv_directory),
    ]

    try:
        subprocess.run(command_arguments, cwd=context.root, check=True)
    except (subprocess.CalledProcessError, OSError) as error:
        raise VirtualEnvironmentCreationFailed from error

    return True


def fetch_dependencies(context: Context, timeout_seconds: int):
    """
    Install pinned dependencies into the local virtual environment.

    Args:
        context: Resolved runtime context for initalisation.
        timeout_seconds: Installation timeout in seconds.

    Raises:
        DependencyInstallationFailed: Dependency installation command failed.
        DependencyInstallationTimedOut: Dependency installation timed out.
    """
    command_arguments = [
        str(context.venv_python),
        "-m",
        "pip",
        "install",
        "--no-input",
        "--disable-pip-version-check",
        "--requirement",
        str(context.requirements_file),
    ]

    try:
        subprocess.run(
            command_arguments,
            cwd=context.root,
            check=True,
            timeout=timeout_seconds,
        )
    except subprocess.CalledProcessError as error:
        # Remove partial state so the next run starts from a known-good baseline.
        if context.venv_directory.exists():
            shutil.rmtree(context.venv_directory)

        raise DependencyInstallationFailed from error
    except subprocess.TimeoutExpired as error:
        # Remove partial state so the next run starts from a known-good baseline.
        if context.venv_directory.exists():
            shutil.rmtree(context.venv_directory)

        raise DependencyInstallationTimedOut from error


def cleanup(
    context: Context,
    created_virtual_environment_this_run: bool,
    installation_completed: bool,
):
    """
    Remove partial virtual-environment state from an interrupted run.

    Args:
        context: Resolved runtime context for initalisation.
        created_virtual_environment_this_run: Whether `.venv` was created now.
        installation_completed: Whether dependency installation finished.
    """
    # Only remove environments created by this run, never a reused `.venv`.
    if not created_virtual_environment_this_run:
        return

    if installation_completed:
        return

    if context.venv_directory.exists():
        shutil.rmtree(context.venv_directory)


def ensure_ipyflow_kernel(context: Context, timeout_seconds: int):
    """
    Install or refresh the ipyflow kernelspec in the environment.

    Args:
        context: Resolved runtime context for initalisation.
        timeout_seconds: Kernel installation timeout in seconds.

    Raises:
        IpyflowKernelInstallationFailed: Kernel installation command failed.
        IpyflowKernelInstallationTimedOut: Kernel installation timed out.
    """
    command_arguments = [
        str(context.venv_python),
        "-m",
        "ipyflow.kernel.install",
        "--sys-prefix",
    ]

    try:
        subprocess.run(
            command_arguments,
            cwd=context.root,
            check=True,
            timeout=timeout_seconds,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except subprocess.CalledProcessError as error:
        raise IpyflowKernelInstallationFailed from error
    except subprocess.TimeoutExpired as error:
        raise IpyflowKernelInstallationTimedOut from error


def ensure_compatibility(context: Context, timeout_seconds: int):
    """
    Run an ipyflow import check for runtime compatibility.

    Args:
        context: Resolved runtime context for initalisation.
        timeout_seconds: Compatibility check timeout in seconds.

    Raises:
        CompatibilityCheckFailed: Compatibility check command failed.
        CompatibilityCheckTimedOut: Compatibility check timed out.
    """
    command_arguments = [
        str(context.venv_python),
        "-c",
        COMPATIBILITY_CHECK_SCRIPT,
    ]

    try:
        subprocess.run(
            command_arguments,
            cwd=context.root,
            check=True,
            timeout=timeout_seconds,
        )
    except subprocess.CalledProcessError as error:
        raise CompatibilityCheckFailed from error
    except subprocess.TimeoutExpired as error:
        raise CompatibilityCheckTimedOut from error


def ensure_notebook_trust(
    context: Context, notebook_paths: tuple[Path, ...], timeout_seconds: int
):
    """
    Trust notebooks for the current user to suppress Jupyter trust warnings.

    Args:
        context: Resolved runtime context for initalisation.
        notebook_paths: Notebook paths to trust through Jupyter.
        timeout_seconds: Trust-command timeout in seconds.

    Raises:
        NotebookTrustFailed: Notebook trust command failed.
        NotebookTrustTimedOut: Notebook trust command timed out.
    """
    command_arguments = [
        str(context.venv_python),
        "-m",
        "jupyter",
        "trust",
        *(str(path) for path in notebook_paths),
    ]

    try:
        subprocess.run(
            command_arguments,
            cwd=context.root,
            check=True,
            timeout=timeout_seconds,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except subprocess.CalledProcessError as error:
        raise NotebookTrustFailed from error
    except subprocess.TimeoutExpired as error:
        raise NotebookTrustTimedOut from error
