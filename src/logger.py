import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional, Union

from src.constants import LOGS_DIR

# LOGGER SETTINGS
LOGGER_NAME = "insureclaim"
LOG_FORMAT = ("[%(asctime)s] %(name)s - %(levelname)s - %(message)s")

DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

MAX_LOG_FILE_SIZE = 5 * 1024 * 1024  # 5 MB
BACKUP_COUNT = 3

_FILE_HANDLER_NAME = "insureclaim_file"
_CONSOLE_HANDLER_NAME = "insureclaim_console"

# INTERNAL HELPERS

def _to_level(level: Union[str, int]) -> int:
    """Convert a logging level name or integer into a valid level."""

    if isinstance(level, int):
        if level not in (logging.DEBUG, logging.INFO, logging.WARNING, logging.ERROR, logging.CRITICAL):
            raise ValueError(f"Invalid logging level: {level}")
        return level

    if not isinstance(level, str):
        raise TypeError("Logging level must be a string or integer.")

    numeric_level = getattr(logging, level.strip().upper(), None)

    if not isinstance(numeric_level, int):
        raise ValueError(f"Invalid logging level: {level}")

    return numeric_level


def _find_handler(logger: logging.Logger, handler_name: str) -> Optional[logging.Handler]:
    """Find a handler by its assigned name."""

    for handler in logger.handlers:
        if handler.get_name() == handler_name:
            return handler

    return None


def _create_formatter() -> logging.Formatter:
    return logging.Formatter(fmt=LOG_FORMAT, datefmt=DATE_FORMAT)

# LOGGER CONFIGURATION

def configure_logger(logger_name: str = LOGGER_NAME, console_level: Union[str, int] = "INFO", file_level: Union[str, int] = "DEBUG", log_to_file: bool = True) -> logging.Logger:
    """
    Configure a project logger.

    Console:
        Displays messages at console_level and above.

    File:
        Writes messages at file_level and above using rotation.

    Repeated calls do not create duplicate handlers.
    """

    console_level = _to_level(console_level)
    file_level = _to_level(file_level)

    logger = logging.getLogger(logger_name)

    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    formatter = _create_formatter()

    # CONSOLE HANDLER

    console_handler = _find_handler(logger, _CONSOLE_HANDLER_NAME)

    if console_handler is None:
        console_handler = logging.StreamHandler()
        console_handler.set_name(_CONSOLE_HANDLER_NAME)
        logger.addHandler(console_handler)

    console_handler.setLevel(console_level)
    console_handler.setFormatter(formatter)

    # ROTATING FILE HANDLER

    file_handler = _find_handler(logger, _FILE_HANDLER_NAME)

    if log_to_file:
        Path(LOGS_DIR).mkdir(parents=True, exist_ok=True)
        if file_handler is None:
            log_file = Path(LOGS_DIR) / "insureclaim.log"
            file_handler = RotatingFileHandler(filename=str(log_file), maxBytes=MAX_LOG_FILE_SIZE,backupCount=BACKUP_COUNT, encoding="utf-8")

            file_handler.set_name(_FILE_HANDLER_NAME)
            logger.addHandler(file_handler)

        file_handler.setLevel(file_level)
        file_handler.setFormatter(formatter)

    elif file_handler is not None:

        logger.removeHandler(file_handler)
        file_handler.close()

    return logger

# PUBLIC LOGGER ACCESS

def get_logger(name: Optional[str] = None) -> logging.Logger:
    """
    Return a project logger or a named child logger.

    Examples:
        get_logger()
        get_logger(__name__)
    """

    root_logger = logging.getLogger(LOGGER_NAME)

    if not any(handler.get_name() == _CONSOLE_HANDLER_NAME
        for handler in root_logger.handlers):
        configure_logger()

    if not name or name == LOGGER_NAME:
        return root_logger

    if name.startswith(LOGGER_NAME + "."):
        return logging.getLogger(name)

    return logging.getLogger(f"{LOGGER_NAME}.{name}")

# LOGGER LEVEL CONTROL

def set_console_level(level: Union[str, int], logger_name: str = LOGGER_NAME) -> None:
    """Change the console handler level without changing file logging."""

    logger = logging.getLogger(logger_name)
    handler = _find_handler(logger, _CONSOLE_HANDLER_NAME)

    if handler is None:
        raise RuntimeError(f"Console handler not configured for logger: {logger_name}")

    handler.setLevel(_to_level(level))


def set_file_level(level: Union[str, int], logger_name: str = LOGGER_NAME) -> None:
    """Change the rotating file handler level."""

    logger = logging.getLogger(logger_name)
    handler = _find_handler(logger, _FILE_HANDLER_NAME)

    if handler is None:
        raise RuntimeError(f"File handler not configured for logger: {logger_name}")

    handler.setLevel(_to_level(level))

# NOTEBOOK LOGGING

def setup_notebook_logging(level: Union[str, int] = "INFO") -> logging.Logger:
    """Configure console-only logging for notebook execution."""

    return configure_logger(logger_name=LOGGER_NAME, console_level=level, log_to_file=False)

# INITIAL PROJECT LOGGER

configure_logger()
