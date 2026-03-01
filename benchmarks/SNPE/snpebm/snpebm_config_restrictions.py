# ===============================================================
#
#  Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
#  All rights reserved.
#  Confidential and Proprietary - Qualcomm Technologies, Inc.
#
# ===============================================================

from __future__ import absolute_import
from .snpebm_constants import *

CONFIG_VALID_DEVICEOSTYPES = [
    CONFIG_DEVICEOSTYPES_ANDROID_AARCH64,
    CONFIG_DEVICEOSTYPES_LE_OE_GCC82,
    CONFIG_DEVICEOSTYPES_LE64_OE_GCC82,
    CONFIG_DEVICEOSTYPES_QNX64_GCC54,
    CONFIG_DEVICEOSTYPES_QNX64_GCC83,
    CONFIG_DEVICEOSTYPES_AARCH64_UBUNTU_GCC75,
    CONFIG_DEVICEOSTYPES_AARCH64_OE_LINUX_GCC93,
    CONFIG_DEVICEOSTYPES_AARCH64_UBUNTU_GCC94,
    CONFIG_DEVICEOSTYPES_AARCH64_OE_LINUX_GCC112,
    CONFIG_DEVICEOSTYPES_AARCH64_OPENWRT_LINUX_GCC133
]

CONFIG_VALID_MEASURMENTS = [
    MEASURE_TIMING,
    MEASURE_MEM
]

