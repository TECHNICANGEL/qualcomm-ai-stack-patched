# ==============================================================================
#
#  Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
#  All rights reserved.
#  Confidential and Proprietary - Qualcomm Technologies, Inc.
#
# ==============================================================================
"""
Logger utils
"""
from qti.aisw.tools.core.utilities.qairt_logging import LogAreas, QAIRTLogger

log_area = LogAreas.register_log_area("MHA2SHA-V2")
logger = QAIRTLogger.register_area_logger(
    log_area, level="INFO", formatter_val="extended", handler_list=["dev_console"]
)
