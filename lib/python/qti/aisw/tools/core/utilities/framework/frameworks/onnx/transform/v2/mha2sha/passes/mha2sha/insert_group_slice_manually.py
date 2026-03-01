# ==============================================================================
#
#  Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
#  All rights reserved.
#  Confidential and Proprietary - Qualcomm Technologies, Inc.
#
# ==============================================================================
"""
This module provides M2sInsertGroupSliceManually pass for mha2sha ir modification
"""

import re

from onnxscript import ir

from qairt.api.transforms.model_transformer_config import M2sStartPoint
from qti.aisw.tools.core.utilities.framework.frameworks.onnx.transform.v2.mha2sha.passes.mha2sha.base_rewriter import (
    M2sBaseRewriter,
)
from qti.aisw.tools.core.utilities.framework.frameworks.onnx.transform.v2.mha2sha.passes.mha2sha.utils import (
    GroupSliceAttrs,
)
from qti.aisw.tools.core.utilities.framework.frameworks.onnx.transform.v2.mha2sha.utils.utils import (
    check_static_shape,
    get_value_numeric_shape,
)


class M2sInsertGroupSliceManually(M2sBaseRewriter):
    """
    Pass to insert (GroupSlice -> Concat) manually, for attention patterns
    that don't follow the standard QKV MatMul pattern (Softmax -> MatMul pattern)

    Example - Start the splitting from  "past_(key|value)_(\d+)_out" in Samsung Gauss3 LLM model
    """

    def __init__(
        self,
        graph: ir.Graph,
        m2s_additional_start_points: list[M2sStartPoint] | None = None,
    ):
        super().__init__(graph)
        if m2s_additional_start_points is None:
            m2s_additional_start_points = []
        self.m2s_additional_start_points = m2s_additional_start_points

    def match(self, node: ir.Node) -> bool:
        node_output = node.outputs[0]

        if node_output.name is None:
            return False

        for start_point in self.m2s_additional_start_points:
            # Get the naming prefix from the graph's extra_info
            if "extra_info" in self.graph.meta:
                naming_prefix = self.graph.meta["extra_info"].naming_policy.prefix
            else:
                naming_prefix = ""

            # Create regex pattern where prefix and .protect suffix appear together or neither do
            # Pattern matches: prefix/name_pattern.protect or name_pattern
            escaped_prefix = re.escape(naming_prefix)

            # Remove anchors: ^, $, \A, \Z, to use the name_prefix regex patten twice
            user_pattern = re.sub(r"^(?:\^|\\A)+|(?:\$|\\Z)+$", "", start_point.name_pattern)

            # If user passes in a pattern like "past_key_\d+_out|past_value_\d+_out"
            # grouping it can make '.protect' bind to all alternations instead of just the last one
            user_pattern = f"(?:{user_pattern})"

            name_pattern = rf"^(?:{user_pattern}|{escaped_prefix}/{user_pattern}\.protect)$"
            self.name_pattern = re.compile(name_pattern)

            if self.name_pattern.fullmatch(node_output.name):
                self.split_axis: int = start_point.split_axis
                self.split_map: dict = start_point.split_map if start_point.split_map is not None else {-1: 1}

                check_static_shape(node_output)

                # Validate that split_axis is within the valid range [0, rank-1]
                node_output_shape = get_value_numeric_shape(node_output)
                tensor_rank = len(node_output_shape)
                if self.split_axis < 0 or self.split_axis >= tensor_rank:
                    raise ValueError(
                        f"split_axis {self.split_axis} is out of range for tensor '{node_output.name}' "
                        f"with rank {tensor_rank}. Valid range is [0, {tensor_rank - 1}]."
                    )

                return True

        return False

    def rewrite(self, node: ir.Node) -> bool:
        node_output_shape = get_value_numeric_shape(node.outputs[0])

        head_axis = self.split_axis

        head_num = node_output_shape[head_axis]

        # Split on head axis
        head_gslice_attrs = GroupSliceAttrs(axis=head_axis)

        if head_num in self.split_map:
            out_head_size = self.split_map[head_num]
        elif -1 in self.split_map:
            out_head_size = self.split_map[-1]
        else:
            out_head_size = 1

        for i, start_i in enumerate(range(0, head_num, out_head_size)):
            end_i = min(start_i + out_head_size, head_num)
            head_gslice_attrs.starts.append(start_i)
            head_gslice_attrs.ends.append(end_i)
            head_gslice_attrs.head_slice_ids.append(i)
            head_gslice_attrs.batch_slice_ids.append(-1)

        assert node.name is not None

        # insert group slice and concat
        _, _ = self.gslice_then_concat(node.outputs[0], head_gslice_attrs, node.name + "/head_gslice_node")

        return True
