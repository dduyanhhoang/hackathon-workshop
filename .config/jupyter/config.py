"""Define repository-scoped defaults for Notebook 7 launches."""

from pathlib import Path

from traitlets.config import get_config

repository_root = Path(__file__).resolve().parents[2]

configuration = get_config()
configuration.JupyterNotebookApp.custom_css = True
configuration.ExtensionApp.open_browser = False
configuration.ServerApp.open_browser = False
configuration.ServerApp.root_dir = str(repository_root)
configuration.ServerApp.token = ""
configuration.ServerApp.password = ""
configuration.ServerApp.file_to_run = str(
    repository_root / "notebooks" / "QWorld Hackathon Workshop.ipynb"
)
configuration.ServerApp.ip = "127.0.0.1"
configuration.ServerApp.port = 8888
configuration.ServerApp.port_retries = 0
configuration.LabServerApp.user_settings_dir = str(
    repository_root / ".cache" / "jupyter" / "lab" / "user-settings"
)
configuration.LabServerApp.workspaces_dir = str(
    repository_root / ".cache" / "jupyter" / "lab" / "workspaces"
)
configuration.FileCheckpoints.checkpoint_dir = ".cache/jupyter/checkpoints"
configuration.MappingKernelManager.default_kernel_name = "ipyflow"
