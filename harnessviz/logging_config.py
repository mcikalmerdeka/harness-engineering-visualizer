"""Console logging with a best-effort file handler."""

from __future__ import annotations

import logging
import sys

from .config import LOG_DIR

_CONFIGURED: set[str] = set()


def setup_logger(name: str = "harnessviz", level: int = logging.INFO) -> logging.Logger:
    """Configure a logger once, keeping console logging reliable.

    File logging is best-effort because Streamlit Community Cloud may not
    allow writes to the repository directory.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    if name in _CONFIGURED:
        return logger

    logger.handlers.clear()

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(
        logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    logger.addHandler(console_handler)

    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(LOG_DIR / "app.log", encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(
            logging.Formatter(
                "%(asctime)s - %(name)s - %(levelname)s - "
                "%(funcName)s:%(lineno)d - %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        logger.addHandler(file_handler)
    except OSError:
        logger.debug("File logging is unavailable; continuing with console only", exc_info=True)

    _CONFIGURED.add(name)
    return logger
