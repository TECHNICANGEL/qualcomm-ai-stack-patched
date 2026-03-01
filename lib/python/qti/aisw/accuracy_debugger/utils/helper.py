# =============================================================================
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# All rights reserved.
# Confidential and Proprietary - Qualcomm Technologies, Inc.
#
# =============================================================================
from datetime import datetime
from logging import Logger
from pathlib import Path
from typing import Optional

from qti.aisw.tools.core.utilities.qairt_logging.log_areas import LogAreas
from qti.aisw.tools.core.utilities.qairt_logging.logging_utility import QAIRTLogger


def get_logger(
    logger_name: str, log_file_path: Path, log_file_name: str, level: str = "INFO"
) -> Logger:
    """Function to get a component specific logger

    Args:
        logger_name (str): Logger name.
        log_file_path (Path): Path to story log file.
        log_file_name (str): Log file name.
        level (str, optional): Log level. Defaults to "INFO".

    Returns:
        Logger: Logger object.
    """
    log_area = LogAreas.register_log_area(logger_name)
    logger = QAIRTLogger.register_area_logger(
        area=log_area,
        level=level,
        formatter_val="simple",
        log_file_path=log_file_path,
        log_file_name=log_file_name,
        handler_list=["user_console", "user_file_handler"],
    )
    return logger


def create_working_directory_with_timestamp(
    sub_directory: str, working_directory: Optional[Path] = None
) -> Path:
    """Creates a working directory with a timestamp.

    This function creates a new directory with a timestamp in the format 'YYYY-MM-DD_HH-MM-SS'
    inside the provided working directory. If the working directory does not exist, it will
    be created. If the provided working directory is not a directory, a FileNotFoundError will be
    raised.

    Args:
        working_directory (Path): The path to the working directory. If None, the current working
                                  directory will be used.
        sub_directory (str): The name of the subdirectory to be created inside the working directory

    Returns:
        Path: The path to the newly created working directory with a timestamp.

    Raises:
        FileNotFoundError: If the provided working directory does not exist and is not None.
    """
    if working_directory is None:
        working_directory = Path.cwd() / "working_directory"
        working_directory.mkdir(parents=True, exist_ok=True)

    # If the provided working directory is not a directory, raise an error

    elif not Path(working_directory).exists():
        raise FileNotFoundError(f"Working directory {working_directory} does not exist.")

    working_directory = Path(working_directory) / sub_directory

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    working_dir = working_directory / timestamp
    working_dir.mkdir(parents=True, exist_ok=True)
    return working_dir
