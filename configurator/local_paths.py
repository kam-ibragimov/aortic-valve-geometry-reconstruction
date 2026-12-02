"""Local machine paths: read from local_paths.yaml in the repository root (the file is not in git).

Template: local_paths.example.yaml; how to fill it in: README, section "Local paths".
"""
import platform
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
LOCAL_PATHS_FILE = REPO_ROOT / "local_paths.yaml"
EXAMPLE_FILE = REPO_ROOT / "local_paths.example.yaml"


def get_data_path(cli_path=None):
    """Path to the data/ folder: the command-line argument if given, otherwise the value
    for the current OS (Windows / Linux) from local_paths.yaml."""
    if cli_path:
        return cli_path

    if not LOCAL_PATHS_FILE.exists():
        raise FileNotFoundError(
            f"File {LOCAL_PATHS_FILE} not found. Copy {EXAMPLE_FILE.name} to local_paths.yaml "
            f"and set the path to data/ in it (see README, \"Local paths\")."
        )

    with open(LOCAL_PATHS_FILE, "r", encoding="utf-8") as file:
        paths = yaml.safe_load(file) or {}

    current_os = platform.system()
    data_path = (paths.get("data_path") or {}).get(current_os)
    if not data_path:
        raise KeyError(f"No data_path for {current_os} in {LOCAL_PATHS_FILE}.")
    return data_path
