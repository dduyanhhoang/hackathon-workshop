"""
Test core initalisation behaviour implemented in `init/__init__.py`.

This module verifies virtual environment lifecycle handling, dependency and
kernel command contracts, timeout and failure mapping, and cleanup semantics.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

import init

INTERPRETER = Path(sys.executable)
REQUIREMENTS = (
    Path(__file__).resolve().parents[1] / ".config" / "requirements.txt"
)


def create_context(root: Path):
    """Create deterministic test context values for core init contracts."""
    venv_directory = root / ".venv"
    return init.Context(
        root=root,
        venv_directory=venv_directory,
        venv_python=(
            init.python_path_windows(venv_directory)
            if sys.platform.startswith("win")
            else init.python_path_posix(venv_directory)
        ),
        requirements_file=REQUIREMENTS,
        notebook_index_file=root
        / "notebooks"
        / "QWorld Hackathon Workshop.ipynb",
    )


def prepare_required_project_files(context):
    """Materialise required files for happy-path contracts."""
    if not REQUIREMENTS.is_file():
        raise AssertionError("The source requirements file is missing.")
    context.notebook_index_file.parent.mkdir(parents=True, exist_ok=True)
    context.notebook_index_file.write_text("{}\n", encoding="utf-8")


def test_resolve_python_path_for_windows():
    """Resolve the expected Windows Python executable path."""
    venv_directory = Path("project/.venv")
    assert init.python_path_windows(venv_directory) == (
        venv_directory / "Scripts" / "python.exe"
    )


def test_resolve_python_path_for_posix():
    """Resolve the expected POSIX Python executable path."""
    venv_directory = Path("project/.venv")
    assert init.python_path_posix(venv_directory) == (
        venv_directory / "bin" / "python"
    )


def test_create_virtual_environment_on_first_run(tmp_path, monkeypatch):
    """Create `.venv` when missing and report created state."""
    context = create_context(tmp_path)
    prepare_required_project_files(context)

    run_calls: list[tuple[list[str], Path]] = []

    def fake_run(command_arguments, *, cwd, check):
        run_calls.append((list(command_arguments), Path(cwd)))
        context.venv_directory.mkdir(parents=True, exist_ok=True)
        context.venv_python.parent.mkdir(parents=True, exist_ok=True)
        context.venv_python.write_text("", encoding="utf-8")
        return subprocess.CompletedProcess(command_arguments, 0)

    monkeypatch.setattr(init.subprocess, "run", fake_run)

    created_virtual_environment = init.ensure_virtual_environment(
        context, interpreter_path=INTERPRETER
    )

    assert created_virtual_environment is True
    assert len(run_calls) == 1
    assert run_calls[0][0] == [
        str(INTERPRETER),
        "-m",
        "venv",
        str(context.venv_directory),
    ]
    assert run_calls[0][1] == context.root


def test_fail_when_virtual_environment_creation_command_fails(
    tmp_path, monkeypatch
):
    """Raise a semantic error when virtual-environment creation fails."""
    context = create_context(tmp_path)

    def failing_run(*args, **kwargs):
        raise subprocess.CalledProcessError(
            returncode=1, cmd=["python", "-m", "venv"]
        )

    monkeypatch.setattr(init.subprocess, "run", failing_run)

    with pytest.raises(init.VirtualEnvironmentCreationFailed):
        init.ensure_virtual_environment(context, interpreter_path=INTERPRETER)


def test_skip_dependency_install_when_virtual_environment_exists(
    tmp_path, monkeypatch
):
    """Skip creation command when `.venv` already exists."""
    context = create_context(tmp_path)
    prepare_required_project_files(context)
    context.venv_directory.mkdir(parents=True, exist_ok=True)
    context.venv_python.parent.mkdir(parents=True, exist_ok=True)
    context.venv_python.write_text("", encoding="utf-8")

    def fail_if_called(*args, **kwargs):
        raise AssertionError(
            "subprocess.run must not be called when `.venv` exists."
        )

    monkeypatch.setattr(init.subprocess, "run", fail_if_called)

    created_virtual_environment = init.ensure_virtual_environment(
        context, interpreter_path=INTERPRETER
    )

    assert created_virtual_environment is False


def test_recreate_virtual_environment_when_existing_directory_is_corrupted(
    tmp_path, monkeypatch
):
    """Recreate `.venv` when directory exists without the expected interpreter."""
    context = create_context(tmp_path)
    prepare_required_project_files(context)
    context.venv_directory.mkdir(parents=True, exist_ok=True)
    stale_marker = context.venv_directory / "stale.txt"
    stale_marker.write_text("partial\n", encoding="utf-8")

    run_calls: list[tuple[list[str], Path]] = []

    def fake_run(command_arguments, *, cwd, check):
        run_calls.append((list(command_arguments), Path(cwd)))
        assert not stale_marker.exists()
        context.venv_directory.mkdir(parents=True, exist_ok=True)
        context.venv_python.parent.mkdir(parents=True, exist_ok=True)
        context.venv_python.write_text("", encoding="utf-8")
        return subprocess.CompletedProcess(command_arguments, 0)

    monkeypatch.setattr(init.subprocess, "run", fake_run)

    created_virtual_environment = init.ensure_virtual_environment(
        context, interpreter_path=INTERPRETER
    )

    assert created_virtual_environment is True
    assert len(run_calls) == 1
    assert run_calls[0][0] == [
        str(INTERPRETER),
        "-m",
        "venv",
        str(context.venv_directory),
    ]
    assert run_calls[0][1] == context.root


def test_delete_virtual_environment_and_fail_when_install_fails(
    tmp_path, monkeypatch
):
    """Delete `.venv` and raise domain error on install failure."""
    context = create_context(tmp_path)
    prepare_required_project_files(context)
    context.venv_directory.mkdir(parents=True, exist_ok=True)
    context.venv_python.parent.mkdir(parents=True, exist_ok=True)
    context.venv_python.write_text("", encoding="utf-8")

    def failing_run(*args, **kwargs):
        raise subprocess.CalledProcessError(
            returncode=1, cmd=["pip", "install"]
        )

    monkeypatch.setattr(init.subprocess, "run", failing_run)

    with pytest.raises(init.DependencyInstallationFailed):
        init.fetch_dependencies(context, timeout_seconds=120)

    assert not context.venv_directory.exists()


def test_fail_when_install_timeout_is_exceeded(tmp_path, monkeypatch):
    """Delete `.venv` and raise domain error on install timeout."""
    context = create_context(tmp_path)
    prepare_required_project_files(context)
    context.venv_directory.mkdir(parents=True, exist_ok=True)
    context.venv_python.parent.mkdir(parents=True, exist_ok=True)
    context.venv_python.write_text("", encoding="utf-8")

    def timeout_run(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd=["pip", "install"], timeout=5)

    monkeypatch.setattr(init.subprocess, "run", timeout_run)

    with pytest.raises(init.DependencyInstallationTimedOut):
        init.fetch_dependencies(context, timeout_seconds=5)

    assert not context.venv_directory.exists()


def test_run_install_with_non_interactive_pip_flags(tmp_path, monkeypatch):
    """Install command must include non-interactive pip flags."""
    context = create_context(tmp_path)
    prepare_required_project_files(context)
    context.venv_directory.mkdir(parents=True, exist_ok=True)
    context.venv_python.parent.mkdir(parents=True, exist_ok=True)
    context.venv_python.write_text("", encoding="utf-8")

    run_calls: list[tuple[list[str], Path, bool, int]] = []

    def successful_run(command_arguments, *, cwd, check, timeout):
        run_calls.append((list(command_arguments), Path(cwd), check, timeout))
        return subprocess.CompletedProcess(command_arguments, 0)

    monkeypatch.setattr(init.subprocess, "run", successful_run)

    init.fetch_dependencies(context, timeout_seconds=120)

    assert len(run_calls) == 1
    assert run_calls[0][0][0] == str(context.venv_python)
    assert "-m" in run_calls[0][0]
    assert "pip" in run_calls[0][0]
    assert "install" in run_calls[0][0]
    assert "--no-input" in run_calls[0][0]
    assert "--disable-pip-version-check" in run_calls[0][0]
    assert "--requirement" in run_calls[0][0]
    assert str(context.requirements_file) in run_calls[0][0]
    assert run_calls[0][1] == context.root
    assert run_calls[0][2] is True
    assert run_calls[0][3] == 120


def test_cleanup_partial_environment_on_keyboard_interrupt(tmp_path):
    """Delete partial `.venv` only when created during this run."""
    context = create_context(tmp_path)
    prepare_required_project_files(context)
    context.venv_directory.mkdir(parents=True, exist_ok=True)

    init.cleanup(
        context,
        created_virtual_environment_this_run=True,
        installation_completed=False,
    )

    assert not context.venv_directory.exists()


def test_keep_virtual_environment_when_cleanup_is_not_required_by_creation(
    tmp_path,
):
    """Keep `.venv` when current run did not create it."""
    context = create_context(tmp_path)
    prepare_required_project_files(context)
    context.venv_directory.mkdir(parents=True, exist_ok=True)

    init.cleanup(
        context,
        created_virtual_environment_this_run=False,
        installation_completed=False,
    )

    assert context.venv_directory.exists()


def test_keep_virtual_environment_when_cleanup_is_not_required_by_installation(
    tmp_path,
):
    """Keep `.venv` when installation has completed successfully."""
    context = create_context(tmp_path)
    prepare_required_project_files(context)
    context.venv_directory.mkdir(parents=True, exist_ok=True)

    init.cleanup(
        context,
        created_virtual_environment_this_run=True,
        installation_completed=True,
    )

    assert context.venv_directory.exists()


def test_install_ipyflow_kernel_with_sys_prefix(tmp_path, monkeypatch):
    """Install the ipyflow kernelspec through the virtual-environment Python."""
    context = create_context(tmp_path)
    prepare_required_project_files(context)
    context.venv_directory.mkdir(parents=True, exist_ok=True)
    context.venv_python.parent.mkdir(parents=True, exist_ok=True)
    context.venv_python.write_text("", encoding="utf-8")

    run_calls: list[tuple[list[str], Path, bool, int, int, int]] = []

    def successful_run(
        command_arguments, *, cwd, check, timeout, stdout, stderr
    ):
        run_calls.append(
            (list(command_arguments), Path(cwd), check, timeout, stdout, stderr)
        )
        return subprocess.CompletedProcess(command_arguments, 0)

    monkeypatch.setattr(init.subprocess, "run", successful_run)

    init.ensure_ipyflow_kernel(context, timeout_seconds=45)

    assert len(run_calls) == 1
    assert run_calls[0][0] == [
        str(context.venv_python),
        "-m",
        "ipyflow.kernel.install",
        "--sys-prefix",
    ]
    assert run_calls[0][1] == context.root
    assert run_calls[0][2] is True
    assert run_calls[0][3] == 45
    assert run_calls[0][4] is subprocess.DEVNULL
    assert run_calls[0][5] is subprocess.DEVNULL


def test_fail_when_ipyflow_kernel_install_timeout_is_exceeded(
    tmp_path, monkeypatch
):
    """Raise domain error when ipyflow kernel installation times out."""
    context = create_context(tmp_path)
    prepare_required_project_files(context)
    context.venv_directory.mkdir(parents=True, exist_ok=True)
    context.venv_python.parent.mkdir(parents=True, exist_ok=True)
    context.venv_python.write_text("", encoding="utf-8")

    def timeout_run(*args, **kwargs):
        raise subprocess.TimeoutExpired(
            cmd=["python", "-m", "ipyflow.kernel.install"], timeout=45
        )

    monkeypatch.setattr(init.subprocess, "run", timeout_run)

    with pytest.raises(init.IpyflowKernelInstallationTimedOut):
        init.ensure_ipyflow_kernel(context, timeout_seconds=45)


def test_trust_notebooks_with_expected_jupyter_command(tmp_path, monkeypatch):
    """Trust notebooks through the virtual-environment Python and Jupyter CLI."""
    context = create_context(tmp_path)
    prepare_required_project_files(context)
    context.venv_directory.mkdir(parents=True, exist_ok=True)
    context.venv_python.parent.mkdir(parents=True, exist_ok=True)
    context.venv_python.write_text("", encoding="utf-8")
    lesson_path = context.root / "notebooks" / "lesson.ipynb"
    lesson_path.parent.mkdir(parents=True, exist_ok=True)
    lesson_path.write_text("{}", encoding="utf-8")

    run_calls: list[tuple[list[str], Path, bool, int, int, int]] = []

    def successful_run(
        command_arguments, *, cwd, check, timeout, stdout, stderr
    ):
        run_calls.append(
            (list(command_arguments), Path(cwd), check, timeout, stdout, stderr)
        )
        return subprocess.CompletedProcess(command_arguments, 0)

    monkeypatch.setattr(init.subprocess, "run", successful_run)

    init.ensure_notebook_trust(
        context,
        notebook_paths=(context.notebook_index_file, lesson_path),
        timeout_seconds=20,
    )

    assert len(run_calls) == 1
    assert run_calls[0][0] == [
        str(context.venv_python),
        "-m",
        "jupyter",
        "trust",
        str(context.notebook_index_file),
        str(lesson_path),
    ]
    assert run_calls[0][1] == context.root
    assert run_calls[0][2] is True
    assert run_calls[0][3] == 20
    assert run_calls[0][4] is subprocess.DEVNULL
    assert run_calls[0][5] is subprocess.DEVNULL


def test_fail_when_notebook_trust_command_fails(tmp_path, monkeypatch):
    """Raise domain error when notebook trust command fails."""
    context = create_context(tmp_path)
    prepare_required_project_files(context)
    context.venv_directory.mkdir(parents=True, exist_ok=True)
    context.venv_python.parent.mkdir(parents=True, exist_ok=True)
    context.venv_python.write_text("", encoding="utf-8")

    def failing_run(*args, **kwargs):
        raise subprocess.CalledProcessError(
            returncode=1, cmd=["python", "-m", "jupyter", "trust"]
        )

    monkeypatch.setattr(init.subprocess, "run", failing_run)

    with pytest.raises(init.NotebookTrustFailed):
        init.ensure_notebook_trust(
            context,
            notebook_paths=(context.notebook_index_file,),
            timeout_seconds=20,
        )


def test_fail_when_notebook_trust_timeout_is_exceeded(tmp_path, monkeypatch):
    """Raise domain error when notebook trust command times out."""
    context = create_context(tmp_path)
    prepare_required_project_files(context)
    context.venv_directory.mkdir(parents=True, exist_ok=True)
    context.venv_python.parent.mkdir(parents=True, exist_ok=True)
    context.venv_python.write_text("", encoding="utf-8")

    def timeout_run(*args, **kwargs):
        raise subprocess.TimeoutExpired(
            cmd=["python", "-m", "jupyter", "trust"], timeout=20
        )

    monkeypatch.setattr(init.subprocess, "run", timeout_run)

    with pytest.raises(init.NotebookTrustTimedOut):
        init.ensure_notebook_trust(
            context,
            notebook_paths=(context.notebook_index_file,),
            timeout_seconds=20,
        )


def test_fail_when_compatibility_check_fails(tmp_path, monkeypatch):
    """Raise domain error when compatibility check command fails."""
    context = create_context(tmp_path)
    prepare_required_project_files(context)
    context.venv_directory.mkdir(parents=True, exist_ok=True)
    context.venv_python.parent.mkdir(parents=True, exist_ok=True)
    context.venv_python.write_text("", encoding="utf-8")

    def failing_run(*args, **kwargs):
        raise subprocess.CalledProcessError(
            returncode=1, cmd=["python", "-c", "..."]
        )

    monkeypatch.setattr(init.subprocess, "run", failing_run)

    with pytest.raises(init.CompatibilityCheckFailed):
        init.ensure_compatibility(context, timeout_seconds=20)


def test_complete_compatibility_check_when_command_succeeds(
    tmp_path, monkeypatch
):
    """Complete compatibility check when command exits successfully."""
    context = create_context(tmp_path)
    prepare_required_project_files(context)
    context.venv_directory.mkdir(parents=True, exist_ok=True)
    context.venv_python.parent.mkdir(parents=True, exist_ok=True)
    context.venv_python.write_text("", encoding="utf-8")

    run_calls: list[tuple[list[str], Path, bool, int]] = []

    def successful_run(command_arguments, *, cwd, check, timeout):
        run_calls.append((list(command_arguments), Path(cwd), check, timeout))
        return subprocess.CompletedProcess(command_arguments, 0)

    monkeypatch.setattr(init.subprocess, "run", successful_run)

    init.ensure_compatibility(context, timeout_seconds=20)

    assert len(run_calls) == 1
    assert run_calls[0][0][0] == str(context.venv_python)
    assert run_calls[0][0][1] == "-c"
    assert "SimulatedAnnealingSampler" in run_calls[0][0][2]
    assert "dwave_networkx" in run_calls[0][0][2]
    assert "sample_set = sampler.sample" in run_calls[0][0][2]
    assert run_calls[0][1] == context.root
    assert run_calls[0][2] is True
    assert run_calls[0][3] == 20


def test_fail_when_compatibility_check_timeout_is_exceeded(
    tmp_path, monkeypatch
):
    """Raise domain error when compatibility check times out."""
    context = create_context(tmp_path)
    prepare_required_project_files(context)
    context.venv_directory.mkdir(parents=True, exist_ok=True)
    context.venv_python.parent.mkdir(parents=True, exist_ok=True)
    context.venv_python.write_text("", encoding="utf-8")

    def timeout_run(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd=["python", "-c", "..."], timeout=20)

    monkeypatch.setattr(init.subprocess, "run", timeout_run)

    with pytest.raises(init.CompatibilityCheckTimedOut):
        init.ensure_compatibility(context, timeout_seconds=20)
