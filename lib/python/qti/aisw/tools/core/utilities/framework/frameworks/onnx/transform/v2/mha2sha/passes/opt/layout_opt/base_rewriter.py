# ==============================================================================
#
#  Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
#  All rights reserved.
#  Confidential and Proprietary - Qualcomm Technologies, Inc.
#
# ==============================================================================
"""
This module provides basic rewriters for layout optimization ir modification
"""
from qti.aisw.tools.core.utilities.framework.frameworks.onnx.transform.v2.mha2sha\
    .base.rewriter import BasePredicateRewriter


class LayoutBasePredicateRewriter(BasePredicateRewriter):
    """Base rewriter for Layout optimization
    """

    def match(self, node):
        raise NotImplementedError

    def rewrite(self, node):
        raise NotImplementedError
