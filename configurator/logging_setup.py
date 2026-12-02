import logging
from datetime import datetime
from pathlib import Path


def setup_loggers(log_folder, prefix=""):
    """Opens the two project loggers in log_folder (created if missing): work_logger (run progress)
    -> [<prefix>_]log_<date>.log and result_logger (results) -> [<prefix>_]result_<date>.log.
    Empty .log files left by earlier runs are deleted first."""
    log_dir = Path(log_folder)
    log_dir.mkdir(parents=True, exist_ok=True)
    for log_file in log_dir.glob("*.log"):
        if log_file.is_file() and log_file.stat().st_size == 0:
            log_file.unlink()

    stamp = datetime.now().strftime("%d-%m-%Y__%H-%M")
    start = f"{prefix}_" if prefix else ""
    for name, kind in (("work_logger", "log"), ("result_logger", "result")):
        logger = logging.getLogger(name)
        logger.setLevel(logging.INFO)
        handler = logging.FileHandler(log_dir / f"{start}{kind}_{stamp}.log", mode="w", encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
