import shutil
from pathlib import Path

from data_preprocessing.text_worker import add_info_logging


def clear_folder(folder_path):
    """Empties the folder (all files and subfolders); creates it if it does not exist."""
    folder = Path(folder_path)
    if not folder.exists():
        folder.mkdir(parents=True, exist_ok=True)
        add_info_logging(f"The folder '{folder}' did not exist, so it was created.", "work_logger")
        return

    for item in folder.iterdir():
        if item.is_file() or item.is_symlink():
            item.unlink()
        elif item.is_dir():
            shutil.rmtree(item)
