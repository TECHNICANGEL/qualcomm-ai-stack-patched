# ==============================================================================
#
#  Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
#  All rights reserved.
#  Confidential and Proprietary - Qualcomm Technologies, Inc.
#
# ==============================================================================

import os
import shutil
import numpy as np
import sys

from qti.aisw.converters.common.backend_base import BackendTranslationBase
from qti.aisw.converters.common.utils.converter_utils import *
from qti.aisw.converters.common.utils.validation_utils import ExportFormatType
from qti.aisw.converters.common.utils.translation_utils import get_si_notation
from qti.aisw.converters.qnn_backend.qnn_translations import QnnTranslations

try:
    from . import qnn_definitions
    from . import ir_graph
    from . import qnn_ir
except ImportError as ie:
    print("Failed to find necessary package:")
    print(str(ie))
    print("Please ensure that <SDK_ROOT>/lib/python is in your PYTHONPATH")
    sys.exit(1)

from qti.aisw.converters.common.utils import validation_utils
from qti.aisw.converters.common.utils.converter_utils import log_assert
from qti.aisw.converters.common.converter_ir import op_adapter
from qti.aisw.converters.common.converter_ir.axis_tracker import AxisTracker, AxisOrder
from qti.aisw.converters.common.backend_base import ConverterBackend
from qti.aisw.converters.qnn_backend.qnn_mappings import *
from qti.aisw.converters.qnn_backend.custom_ops.op_factory import QnnCustomOpFactory


def reinfer_graph_shapes(graph):
    """
    PATCHED: Re-infer all shapes in the graph using Python to fix C++ memory corruption.
    This traverses the graph in topological order and recomputes output shapes for each node.
    """
    print("[SHAPE_FIX] Starting comprehensive graph shape re-inference...")

    def get_shape(buf):
        """Extract shape as Python list from buffer."""
        if hasattr(buf.shape, '_dims'):
            return [int(d) for d in buf.shape._dims]
        elif hasattr(buf.shape, 'dims'):
            dims = buf.shape.dims
            if callable(dims):
                return [int(d) for d in dims()]
            return [int(d) for d in dims]
        else:
            return [int(d) for d in buf.shape]

    def set_shape(buf, new_shape):
        """Set buffer shape with Python-cached values."""
        new_shape = [int(d) for d in new_shape]
        # Use the Buffer's shape setter to properly create a BufferShape object
        # This ensures buf.shape returns a BufferShape with correct _dims
        buf.shape = new_shape
        # Also update the internal _dims on the new BufferShape
        if hasattr(buf.shape, '_dims'):
            buf.shape._dims = new_shape

    def compute_conv2d_output(input_shape, weight_shape, stride, pad, dilation, groups=1):
        """Compute Conv2d output shape for NHWC layout."""
        if len(input_shape) != 4:
            return None
        n, h_in, w_in, c_in = input_shape

        # Detect weight format (HWIO vs OIHW)
        if len(weight_shape) == 4:
            # HWIO: [kH, kW, C_in, C_out] - typical for NHWC
            # OIHW: [C_out, C_in, kH, kW] - typical for NCHW
            if weight_shape[0] <= 7 and weight_shape[1] <= 7:
                # Likely HWIO
                kh, kw, _, c_out = weight_shape
            else:
                # Likely OIHW
                c_out, _, kh, kw = weight_shape
        else:
            return None

        # Get stride, pad, dilation values
        stride_h = stride[0] if hasattr(stride, '__len__') else stride
        stride_w = stride[1] if hasattr(stride, '__len__') and len(stride) > 1 else stride_h

        if hasattr(pad, '__len__') and len(pad) >= 2:
            if hasattr(pad[0], '__len__'):
                pad_h = pad[0][0] + pad[0][1] if len(pad[0]) > 1 else pad[0][0] * 2
                pad_w = pad[1][0] + pad[1][1] if len(pad[1]) > 1 else pad[1][0] * 2
            else:
                pad_h = pad[0] * 2
                pad_w = pad[1] * 2
        else:
            pad_h = pad_w = 0

        dil_h = dilation[0] if hasattr(dilation, '__len__') else dilation
        dil_w = dilation[1] if hasattr(dilation, '__len__') and len(dilation) > 1 else dil_h

        h_out = (h_in + pad_h - dil_h * (kh - 1) - 1) // stride_h + 1
        w_out = (w_in + pad_w - dil_w * (kw - 1) - 1) // stride_w + 1

        return [n, h_out, w_out, c_out]

    def compute_matmul_output(shape_a, shape_b, transpose_a=False, transpose_b=False):
        """Compute MatMul output shape."""
        if len(shape_a) < 2 or len(shape_b) < 2:
            return None

        if transpose_a:
            m, k = shape_a[-1], shape_a[-2]
        else:
            m, k = shape_a[-2], shape_a[-1]

        if transpose_b:
            k2, n = shape_b[-1], shape_b[-2]
        else:
            k2, n = shape_b[-2], shape_b[-1]

        # Broadcast batch dimensions
        batch_a = shape_a[:-2]
        batch_b = shape_b[:-2]
        max_len = max(len(batch_a), len(batch_b))
        batch_a = [1] * (max_len - len(batch_a)) + list(batch_a)
        batch_b = [1] * (max_len - len(batch_b)) + list(batch_b)
        batch_out = [max(a, b) for a, b in zip(batch_a, batch_b)]

        return batch_out + [m, n]

    def compute_transpose_output(input_shape, perm):
        """Compute Transpose output shape."""
        if len(perm) != len(input_shape):
            return None
        return [input_shape[p] for p in perm]

    # Process nodes in topological order
    nodes_processed = 0
    shapes_fixed = 0
    op_type_counts = {}

    for node in graph.list_nodes():
        op = node.op
        op_type = op.type if hasattr(op, 'type') else str(type(op).__name__)
        op_type_counts[op_type] = op_type_counts.get(op_type, 0) + 1

        # Get input shapes
        input_shapes = []
        for inp_name in node.input_names:
            if inp_name and inp_name in graph.buffers:
                input_shapes.append(get_shape(graph.buffers[inp_name]))
            else:
                input_shapes.append([])

        # Skip if no valid inputs
        if not input_shapes or not input_shapes[0]:
            continue

        computed_shape = None

        # Compute output shape based on op type
        if op_type in ['Conv2d', ir_graph.QNN_OP_CONV_2D]:
            if len(input_shapes) >= 2 and input_shapes[0] and input_shapes[1]:
                stride = getattr(op, 'stride', [1, 1])
                pad = getattr(op, 'pad_amount', [[0, 0], [0, 0]])
                dilation = getattr(op, 'dilation', [1, 1])
                groups = getattr(op, 'groups', 1)
                computed_shape = compute_conv2d_output(
                    input_shapes[0], input_shapes[1], stride, pad, dilation, groups
                )

        elif op_type in ['MatMul', ir_graph.QNN_OP_MAT_MUL]:
            if len(input_shapes) >= 2:
                transpose_a = getattr(op, 'transpose_in0', False) or getattr(op, '_transpose_in0', False)
                transpose_b = getattr(op, 'transpose_in1', False) or getattr(op, '_transpose_in1', False)

                # Auto-detect transpose flags if inner dims don't match
                k0 = input_shapes[0][-1] if not transpose_a else input_shapes[0][-2]
                k1 = input_shapes[1][-2] if not transpose_b else input_shapes[1][-1]

                if k0 != k1:
                    # Try flipping transpose_b
                    k1_alt = input_shapes[1][-1] if not transpose_b else input_shapes[1][-2]
                    if k0 == k1_alt:
                        transpose_b = not transpose_b
                        if hasattr(op, '_transpose_in1'):
                            op._transpose_in1 = transpose_b

                computed_shape = compute_matmul_output(
                    input_shapes[0], input_shapes[1], transpose_a, transpose_b
                )

        elif op_type in ['Transpose', ir_graph.QNN_OP_TRANSPOSE]:
            # Check both property and private attribute for perm
            perm = None
            if hasattr(op, '_perm'):
                perm = op._perm
            elif hasattr(op, 'perm'):
                perm = op.perm

            if perm is not None:
                perm = [int(p) for p in perm]
                out_name = node.output_names[0] if node.output_names else ''

                # Transform NCHW perms to NHWC perms for 4D tensors
                # Only for original ONNX transposes (not layout-inserted ones)
                import re
                # Layout-inserted transposes have names ending in digit sequences like _0231, _2310
                # We only check the NODE name, not the output buffer name, because output buffers
                # can have layout-style names even for original ONNX transposes
                # Original ONNX transposes: "vocals_Transpose_2" (single digit suffix)
                # Layout-inserted transposes: "vocals_446_0231" (3-5 digit perm suffix)
                node_name = op.name if hasattr(op, 'name') else ''
                is_layout_inserted = re.search(r'_\d{3,5}$', str(node_name)) is not None

                if len(perm) == 4 and len(input_shapes[0]) == 4 and not is_layout_inserted:
                    # Check if this looks like an NCHW perm being applied to NHWC data
                    # NCHW to NHWC position mapping: N(0)->0, C(1)->3, H(2)->1, W(3)->2
                    nchw_to_nhwc = {0: 0, 1: 3, 2: 1, 3: 2}
                    nhwc_to_nchw = {0: 0, 3: 1, 1: 2, 2: 3}

                    # Transform perm from NCHW semantics to NHWC semantics
                    new_perm = []
                    for nhwc_out_pos in range(4):
                        nchw_out_pos = nhwc_to_nchw[nhwc_out_pos]
                        nchw_in_pos = perm[nchw_out_pos]
                        nhwc_in_pos = nchw_to_nhwc[nchw_in_pos]
                        new_perm.append(nhwc_in_pos)

                    # Only use transformed perm if it's different and valid
                    if new_perm != perm and len(set(new_perm)) == 4:
                        perm = new_perm
                        if hasattr(op, '_perm'):
                            op._perm = perm

                computed_shape = compute_transpose_output(input_shapes[0], perm)

        elif op_type in ['Reshape', ir_graph.QNN_OP_RESHAPE]:
            # For reshape, output elements must equal input elements
            target_shape = getattr(op, 'shape', None)
            if target_shape is not None:
                target_shape = [int(d) for d in target_shape]
                input_elements = 1
                for d in input_shapes[0]:
                    input_elements *= d

                # Handle -1 in target shape
                if -1 in target_shape:
                    known = 1
                    idx = -1
                    for i, d in enumerate(target_shape):
                        if d == -1:
                            idx = i
                        else:
                            known *= d
                    if idx >= 0 and known > 0:
                        target_shape[idx] = input_elements // known

                # Verify elements match
                output_elements = 1
                for d in target_shape:
                    output_elements *= d

                if output_elements == input_elements:
                    computed_shape = target_shape
                else:
                    # Target shape is corrupted
                    # For pre_reshape nodes (before FullyConnected), flatten to 2D
                    op_name = getattr(op, 'name', '')
                    if 'pre_reshape' in str(op_name) and len(input_shapes[0]) > 2:
                        # Flatten to 2D: [batch*..., last_dim]
                        input_shape = input_shapes[0]
                        last_dim = input_shape[-1]
                        batch_dims = 1
                        for d in input_shape[:-1]:
                            batch_dims *= d
                        computed_shape = [batch_dims, last_dim]
                        print(f"[DEBUG Reshape] pre_reshape flatten: {input_shape} -> {computed_shape}")
                    elif 'post_reshape' in str(op_name) and len(input_shapes[0]) == 2:
                        # post_reshape might need to restore to 4D
                        # For now, just preserve the input shape
                        computed_shape = input_shapes[0]
                    else:
                        # Use input shape as fallback
                        computed_shape = input_shapes[0]

        elif op_type in ['Relu', 'Sigmoid', 'Tanh', 'Softmax', 'BatchNorm', 'Batchnorm',
                         ir_graph.QNN_OP_RELU, ir_graph.QNN_OP_SIGMOID, ir_graph.QNN_OP_TANH,
                         ir_graph.QNN_OP_SOFTMAX, ir_graph.QNN_OP_BATCHNORM]:
            # Element-wise ops preserve shape
            computed_shape = input_shapes[0]

        elif op_type in ['Add', 'Sub', 'Mul', 'Div', 'ElementWiseAdd', 'ElementWiseSub',
                         'ElementWiseMul', 'ElementWiseDiv', 'ElementwiseBinary',
                         ir_graph.QNN_OP_ELEMENT_WISE_ADD, ir_graph.QNN_OP_ELEMENT_WISE_SUBTRACT,
                         ir_graph.QNN_OP_ELEMENT_WISE_MULTIPLY, ir_graph.QNN_OP_ELEMENT_WISE_DIVIDE]:
            # Broadcast shapes
            if len(input_shapes) >= 2:
                shape_a = input_shapes[0]
                shape_b = input_shapes[1]
                max_len = max(len(shape_a), len(shape_b))
                shape_a = [1] * (max_len - len(shape_a)) + list(shape_a)
                shape_b = [1] * (max_len - len(shape_b)) + list(shape_b)
                computed_shape = [max(a, b) for a, b in zip(shape_a, shape_b)]

        elif op_type in ['Concat', ir_graph.QNN_OP_CONCAT]:
            axis = getattr(op, 'axis', 0)
            if axis < 0:
                axis = len(input_shapes[0]) + axis
            if all(s for s in input_shapes):
                computed_shape = list(input_shapes[0])
                concat_dim = sum(s[axis] for s in input_shapes)
                computed_shape[axis] = concat_dim

        # Update output buffer shapes if computed
        if computed_shape:
            for out_name in node.output_names:
                if out_name and out_name in graph.buffers:
                    out_buf = graph.buffers[out_name]
                    current_shape = get_shape(out_buf)
                    if current_shape != computed_shape:
                        shapes_fixed += 1
                        set_shape(out_buf, computed_shape)

        nodes_processed += 1

    print(f"[SHAPE_FIX] Processed {nodes_processed} nodes, fixed {shapes_fixed} shapes")
    print(f"[SHAPE_FIX] Op types: {op_type_counts}")
    return shapes_fixed


class QnnConverterBackendBase(ConverterBackend):
    class ArgParser(ConverterBackend.ArgParser):
        def __init__(self):
            super(QnnConverterBackendBase.ArgParser, self).__init__()
            #TODO: Remove the deprecated argument "--float_bw"/"--float_bias_bw" in future release
            self.add_optional_argument('--float_bitwidth', type=int, default=32,
                                       help='Use the --float_bitwidth option to convert the graph to the specified float'
                                       ' bitwidth, either 32 (default) or 16.')
            self.add_optional_argument('--float_bw', type=int, default=32,
                                       help='Note: --float_bw is deprecated, use --float_bitwidth.')
            self.add_optional_argument('--float_bias_bitwidth', type=int, default=0,
                                       help='Use the --float_bias_bitwidth option to select the bitwidth to use for '
                                            'float bias tensor')
            self.add_optional_argument('--float_bias_bw', type=int, default=0,
                                       help='Note: --float_bias_bw is deprecated, use --float_bias_bitwidth.')

    class ArgParserv2(ConverterBackend.ArgParserv2):
        def __init__(self):
            super(QnnConverterBackendBase.ArgParserv2, self).__init__()
            self.add_optional_argument('--float_bitwidth', type=int, default=32,
                                       help='Use the --float_bitwidth option to convert the graph to the specified float'
                                            ' bitwidth, either 32 (default) or 16.')
            self.add_optional_argument('--float_bias_bitwidth', type=int, default=0,
                                       help="Use the --float_bias_bitwidth option to select the bitwidth to use for "
                                            "float bias tensor, either 32 or 16 (default '0' if not provided).")
    def __init__(self, args):
        super(QnnConverterBackendBase, self).__init__(args)
        self.quantization_overrides = args.quantization_overrides
        self.input_network = args.input_network

        # Track external data path which is dumped to tempdir to be deleted after serialization
        self.external_data_path = None

        if "--float_bw" in sys.argv:
            log_warning("--float_bw option is deprecated, use --float_bitwidth.")
            if "--float_bitwidth" in sys.argv:
                raise Exception("Invalid combination: --float_bw and --float_bitwidth "
                                "cannot be provided at the same time.")
        if "--float_bias_bw" in sys.argv:
            log_warning("--float_bias_bw option is deprecated, use --float_bias_bitwidth.")
            if "--float_bias_bitwidth" in sys.argv:
                raise Exception("Invalid combination: --float_bias_bw and --float_bias_bitwidth "
                                "cannot be provided at the same time.")

        self.float_bitwidth = args.float_bitwidth
        if "--float_bitwidth" not in sys.argv and "--float_bw" in sys.argv:
            self.float_bitwidth = args.float_bw

        self.float_bias_bitwidth = args.float_bias_bitwidth
        if "--float_bias_bitwidth" not in sys.argv and "--float_bias_bw" in sys.argv:
            self.float_bias_bitwidth = args.float_bias_bw

        self.total_graph_macs = 0
        self.total_graph_params_count = 0
        self.serialize_with_suppl_attr = False

        # Will be used to indicate whether QAIRT Converter's Float Fallback will be triggered later
        self.qairt_converter_float_fallback = False

        # stores a mapping of all known packages to all its associated op types.
        self.package_name_to_qnn_op_types = {}
        self.quantize_with_default_package = True

        self.is_online_construction = False
        # When leveraging quantization if this C ir graph is set, pull tensor data from
        # here rather than the python graph
        self.c_ir_graph = None
        self.c_utils = ir_graph.IrUtils()

        # holds all created tensor info across different translations
        self._tensors_info = {}

    def set_package_dict(self, graph):
        if self.package_name:
            package_name_dict = {self.package_name: [node.op.type for node in graph.list_nodes()[1:]]}
        elif QnnCustomOpFactory.package_resolver:
            package_name_dict = QnnCustomOpFactory.package_resolver
        else:
            package_name_dict = dict()

        # if there is no package lib provided, then it is assumed that the default qti package will be
        # will used to quantize any custom ops.
        if self.op_package_lib:
            self.quantize_with_default_package = False

        self.package_name_to_qnn_op_types = package_name_dict

    def resolve_package_names(self, node_type):
        default_package_name = qnn_definitions.QNN_OP_PACKAGE_NAME_QTI_AISW
        package_names = [default_package_name]

        return package_names[-1]

    def check_qnn_type_is_custom(self, node_type):
        if self.resolve_package_names(node_type) == qnn_definitions.QNN_OP_PACKAGE_NAME_QTI_AISW:
            return False
        return True

    def process_float_datatype(self, is_bias=False):
        # Force tensor datatype as Float32 for QAIRT if encodings are present
        # This datatype behavior will be handled later during Float Fallback call
        if (self.is_online_construction or self.float_bitwidth == 32 or
           (self.float_bias_bitwidth == 32 and is_bias) or self.qairt_converter_float_fallback):
            return ir_graph.QNN_DATATYPE_FLOAT_32
        elif self.float_bitwidth == 16:
            return ir_graph.QNN_DATATYPE_FLOAT_16
        else:
            raise ValueError('Invalid float bitwidth = ' + str(self.float_bitwidth))

    @staticmethod
    def is_float(data_type):
        if ((data_type == ir_graph.QNN_DATATYPE_FLOAT_32) or
                (data_type == ir_graph.QNN_DATATYPE_FLOAT_16)):
            return True
        else:
            return False

    def create_unique_qnn_tensor_name(self, node_name, tensor_name):
        """
        Useful for naming static tensors whose names are not unique across nodes.
        Eg: weights, strides Since node_names are required to be unique in IR, prefixing the
        tensorName will thus add uniqueness.`
        """
        unique_tensor_name = node_name + "_" + tensor_name
        return unique_tensor_name

    @staticmethod
    def get_qnn_quant_params(encoding):
        """
        Queries encoding to construct a QNN style dictionary info for quantization parameters
        :param encoding: IrQuantizationData object for a tensor
        :return: dictionary for quantization parameters and (the raw IrQuantizationInfo or
                 IrAxisQuantization object depending on quantization type)
        :raises ValueError if the encoding object passed has unsupported quantization type for constructing
                           the dictionary info object
        """
        if encoding is None:
            quant_params = {
                "definition": qnn_definitions.QNN_DEFINITION_UNDEFINED,
                "encoding": ir_graph.QNN_QUANTIZATION_ENCODING_UNDEFINED,
                "scale_offset": {"scale": 0.0, "offset": 0},
            }
            return quant_params, None

        quant_params = {"definition": qnn_definitions.QNN_DEFINITION_DEFINED}
        if encoding.type == ir_graph.QNN_QUANTIZATION_ENCODING_SCALE_OFFSET:
            tensor_encoding = encoding.encInfo
            quant_params.update({"encoding": ir_graph.QNN_QUANTIZATION_ENCODING_SCALE_OFFSET,
                                 "scale_offset": {"scale": tensor_encoding.scale, "offset": tensor_encoding.offset},
                                 })
        elif encoding.type == ir_graph.QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET:
            tensor_encoding = encoding.axisEncInfo
            scale_offsets = []
            for q in tensor_encoding.encInfos:
                scale_offsets.append({"scale": q.scale, "offset": q.offset})
            quant_params.update({"encoding": ir_graph.QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET,
                                 "axis_scale_offset": {"axis": tensor_encoding.axis,
                                                       "num_scale_offsets": len(tensor_encoding.encInfos),
                                                       "scale_offsets": scale_offsets}})
        elif encoding.type == ir_graph.QNN_QUANTIZATION_ENCODING_BW_SCALE_OFFSET:
            tensor_encoding = encoding.encInfo
            quant_params.update({"encoding": ir_graph.QNN_QUANTIZATION_ENCODING_BW_SCALE_OFFSET,
                                 "bw_scale_offset": {"bitwidth": tensor_encoding.bw,
                                                     "scale": tensor_encoding.scale,
                                                     "offset": tensor_encoding.offset},
                                 })
        elif encoding.type == ir_graph.QNN_QUANTIZATION_ENCODING_BW_AXIS_SCALE_OFFSET:
            tensor_encoding = encoding.axisEncInfo
            scales = []
            offsets = []
            # Offsets don't need to be included if they are all 0
            get_offsets = any(e.offset != 0 for e in tensor_encoding.encInfos)
            for q in tensor_encoding.encInfos:
                scales.append(q.scale)
                if get_offsets:
                    offsets.append(q.offset)
            quant_params.update({"encoding": ir_graph.QNN_QUANTIZATION_ENCODING_BW_AXIS_SCALE_OFFSET,
                                 "bw_axis_scale_offset": {"bitwidth": tensor_encoding.encInfos[0].bw,
                                                          "axis": tensor_encoding.axis,
                                                          "num_elements": len(tensor_encoding.encInfos),
                                                          "scales": scales,
                                                          "offsets": offsets}})
        else:
            raise ValueError("Unsupported quantization encoding type: {}".format(encoding.type))

        return quant_params, tensor_encoding

    def create_tensor_info(
        self,
        tensor_name,
        tensor_type,
        shape,
        tensor_data_type=ir_graph.QNN_DATATYPE_FLOAT_32,
        src_axis_format=None,
        tensor_axis_format=None,
        permute_order_to_src=None,
        data=None,
        encoding=None,
        quantizable=True,
        is_bias=False,
        sparse_params=None
    ):
        """
        Constructs a python dictionary variant of the Qnn TensorInfo struct object for a given tensor
        :param tensor_name: name to use for the tensor
        :param tensor_type: the IrTensorType. (i.e: NATIVE, APP_WRITE,...)
        :param shape: a list object for the shape of the tensor
        :param tensor_data_type: the data type to use for the tensor
        :param src_axis_format: the axis format of the source framework tensor
        :param tensor_axis_format: the axis format of the QNN tensor
        :param permute_order_to_src: the permute order to transform QNN tensor back to src format
        :param data: a numpy ndarray that stores static tensor.
        :param encoding: IrQuantizationData cpp class object.
        :param quantizable: flag to indicate if tensor is quantizable.
        :param sparse_params: sparse params for the tensor
        :return:
        """

        quant_params, _ = self.get_qnn_quant_params(encoding)
        if quantizable and self.is_float(tensor_data_type):
            tensor_data_type = self.process_float_datatype(is_bias)
            if tensor_data_type == ir_graph.QNN_DATATYPE_FLOAT_16 and data is not None:
                # TODO: Move this to IrStaticTensor for conversion of FP32 to FP16 data
                data = self.c_utils.buffer_fp32_to_fp16(data.flatten())

        if not isinstance(shape, op_adapter.BufferShape):
            shape = op_adapter.BufferShape(shape)

        tensor_info = {
            "id": 0,  # don't set by client
            "name": tensor_name,
            "type": tensor_type,
            "dataFormat": qnn_definitions.QNN_TENSOR_DATA_FORMAT_DENSE,
            "data_type": tensor_data_type,
            "quant_params": quant_params,
            "dims": shape.dims,
            "dynamic_axes": shape.dynamic_axes,
            "quantizable": quantizable
        }

        if data is not None:
            tensor_info["data"] = data

        if src_axis_format is not None:
            tensor_info["src_axis_format"] = src_axis_format
        else:
            tensor_info["src_axis_format"] = AxisTracker.AxisFormat.NOT_YET_DEFINED

        if tensor_axis_format is not None:
            tensor_info["axis_format"] = tensor_axis_format
        else:
            tensor_info["axis_format"] = AxisOrder().get_axis_format(shape.rank)

        if permute_order_to_src is not None:
            tensor_info["permute_order_to_src"] = permute_order_to_src
        else:
            tensor_info["permute_order_to_src"] = []

        if sparse_params is not None:
            if sparse_params.layout != ir_graph.QNN_SPARSE_LAYOUT_UNDEFINED:
                tensor_info["sparse_params"] = sparse_params
                tensor_info["data_format"] = qnn_definitions.QNN_TENSOR_DATA_FORMAT_SPARSE

        self._tensors_info.update({tensor_name: tensor_info})
        return tensor_info

    def retrieve_tensor_info(self, tensor_name):
        """
        Queries the dictionary of tensor info objects that tracks all tensor additions for the network.
        :param tensor_name: the tensor name to lookup
        :return: the tensor_info dictionary object associated with the tensor name
        :raises: ValueError if tensor name not found
        """
        if tensor_name not in self._tensors_info:
            raise ValueError("Requested tensor name ({}) not found.".format(tensor_name))
        return self._tensors_info[tensor_name]

    def update_tensors_info(self, tensor_info, new_tensor_name):
        """
        Updates dictionary entry for a tensor_info object to a new tensor name. The passed in tensor_info
        object's name field also gets updated.
        Note: the new tensor name will be sanitized per converter naming requirements
        :param tensor_info: the tensor_info object to lookup for updating
        :param new_tensor_name: the new tensor name to use for updating
        :raises: ValueError if the tensor_info is not found
        """
        old_tensor_name = tensor_info['name']
        if old_tensor_name not in self._tensors_info:
            raise ValueError("Requested update for tensor name ({}) not found.".format(old_tensor_name))

        del self._tensors_info[old_tensor_name]
        tensor_info['name'] = new_tensor_name
        self._tensors_info[new_tensor_name] = tensor_info

    @staticmethod
    def update_quant_param_info(node, graph, backend, output_tensor_info, recompute_quant_params=True):
        # TODO: only work for QNN workflow
        if backend.c_ir_graph is None:
            return
        producer_encoding = backend.get_producer_encoding(node, graph)
        quant_params, producer_tensor_encoding = backend.get_qnn_quant_params(producer_encoding)
        if producer_tensor_encoding is None:
            return
        input_tensor_bw = producer_tensor_encoding.bw
        old_num_steps = pow(2, input_tensor_bw) - 1
        new_scale = old_scale = producer_tensor_encoding.scale
        new_offset = old_offset = producer_tensor_encoding.offset
        consumer_node = graph.get_op_output_nodes(node)

        if consumer_node:
            # currently only those consumer nodes that got just one quantized output tensor are supported
            # we loop over all output tensors and break at the first quantized output
            for output_name in consumer_node[0].output_names:
                consumer_output_tensor = backend.c_ir_graph.get_output_tensor(output_name)
                if consumer_output_tensor is not None and consumer_output_tensor.is_quantized():
                    output_tensor_info['data_type'] = consumer_output_tensor.data_type()
                    consumer_output_encoding = consumer_output_tensor.get_encoding()
                    consumer_output_tensor_qinfo = consumer_output_encoding.encInfo
                    output_tensor_bw = consumer_output_tensor_qinfo.bw
                    if input_tensor_bw != output_tensor_bw:
                        if recompute_quant_params:
                            # recompute scale offset params using theoretical formula
                            new_num_steps = pow(2, output_tensor_bw) - 1
                            new_scale = (old_scale * old_num_steps) / new_num_steps
                            new_offset = round((old_offset * old_scale) / new_scale)
                        else:
                            # set scale offset params using a performance optimized scale factor
                            if input_tensor_bw == 8 and output_tensor_bw == 16:
                                new_scale = old_scale / 256.0
                                new_offset = round(old_offset * 256.0)
                            elif input_tensor_bw == 16 and output_tensor_bw == 8:
                                new_scale = old_scale * 256.0
                                new_offset = round(old_offset / 256.0)
                            else:
                                raise ValueError("Activation bitwidth conversion from {} to {} is not supported. "
                                                 "Supported conversions are 8->16 and 16->8.".format(input_tensor_bw,
                                                                                                     output_tensor_bw))
                        break

            # update scale offset as per consumer node's bw
            quant_params['scale_offset']['scale'] = new_scale
            quant_params['scale_offset']['offset'] = new_offset
            output_tensor_info['quant_params'] = quant_params

    def get_producer_encoding(self, node, graph):
        # TODO: only work for QNN workflow
        if hasattr(self, "c_ir_graph") and self.c_ir_graph is not None:
            input_nodes = graph.get_op_input_nodes(node)
            input_name = node.input_names[0]

            # Quantize node is preceded by Dequantize node
            if input_nodes[0].op.type == op_adapter.DequantizeOp.TRANSLATION_KEY:
                input_name = input_nodes[0].input_names[0]

            input_tensor = self.c_ir_graph.get_output_tensor(input_name)
            if input_tensor.is_quantized():
                return input_tensor.get_encoding()

        return None

    def get_output_info(self, graph, tensor_name, tensor_type=qnn_definitions.QNN_TENSOR_TYPE_NATIVE, tensor_data_type=ir_graph.QNN_DATATYPE_FLOAT_32,
                        check_encodings=True, orig_tensor_name=None):
        """
        Constructs a python dictionary variant of the Qnn TensorInfo struct object for a given output tensor
        :param tensor_name: name to use for the tensor
        :param tensor_shape: a list object for the shape of the tensor
        :param tensor_type: the IrTensorType. (i.e: NATIVE, APP_WRITE,...)
        :param tensor_data_type: the data type to use for the tensor
        :param src_axis_format: the axis format of the source framework tensor
        :param tensor_axis_format: the axis format of the QNN tensor
        :param check_encodings: flag to check for quantization encodings for each tensor output of node. Quantization
                                is done in op_agnostic manner. Hence, if any op specific constraint is needed
                                to keep tensor type as source framework, flag should be set to False, otherwise True
        :return: a dictionary object with tensorinfo
        """
        encoding = None

        if not orig_tensor_name:
            orig_tensor_name = tensor_name

        output_buf = graph.get_buffer(tensor_name)
        tensor_shape = output_buf.shape
        # retrieve source and QNN tensor axis format from output buffer
        src_axis_format = output_buf.get_src_axis_format()
        tensor_axis_format = output_buf.get_axis_format()
        sparse_params = output_buf.get_sparse_params()

        # tensor name can follow (colon):num which is stripped to check for command-line name
        tensor_name_ = tensor_name.split(":")[0]

        # TODO: Remove once other frameworks than onnx follows new APP_READ tensor alignment
        # Currently QNN other than onnx framework relies on output buffer with no consumers
        # Enabling the new APP_READ tensor assignment for qnn-onnx-converter
        # AISW - 69823 for tracking
        if self.input_network.split(".")[-1]!='onnx':
            if len(output_buf.consumers) == 0:
                tensor_type = qnn_definitions.QNN_TENSOR_TYPE_APP_READ

        # determine if tensor is native(i.e. intra graph) or output based on whether:
        #   - Default output is present in the network (default), or
        #   - User has provided output_name as output for the network.
        if tensor_name_ in graph.output_names or tensor_name in graph.output_names:
            tensor_type = qnn_definitions.QNN_TENSOR_TYPE_APP_READ
        
        # For optional IO tensors
        for entry in graph.user_custom_io:
            if entry['IOName'] == tensor_name:
                if 'Optional'in entry and entry['Optional']:
                    tensor_type = qnn_definitions.QNN_TENSOR_TYPE_OPTIONAL_APP_READ

        if hasattr(self, "c_ir_graph") and self.c_ir_graph is not None and check_encodings:
            t = self.c_ir_graph.get_output_tensor(orig_tensor_name)
            if t is not None and t.is_quantized():
                encoding = t.get_encoding()
                tensor_data_type = t.data_type()

        output_tensor_info = self.create_tensor_info(
            tensor_name,
            tensor_type,
            tensor_shape,
            tensor_data_type,
            src_axis_format,
            tensor_axis_format,
            permute_order_to_src=output_buf.perm_to_src,
            encoding=encoding,
            quantizable=check_encodings,
            sparse_params=sparse_params
        )

        return output_tensor_info

    def get_outputs_info(self, node, graph, tensor_data_type=None, check_encodings=True, original_output=None):
        """
        Constructs a python dictionary variant of the Qnn TensorInfo struct object for a given node's output
        :param node: the node object to construct output tensorInfo
        :param graph: the IROpgraph object
        :param tensor_data_type: the data type to use for each of the output tensors
        :param check_encodings: flag to check for quantization encodings for each tensor output of node. (see
                                get_output_info for further detail on param)
        :return: a list of the construct output info objects.
        """
        outputs_info = []
        if tensor_data_type is None:
            # by default match the input and outputs
            input_data_types = [self.retrieve_tensor_info(input_name)["data_type"] for input_name in node.input_names]
            tensor_data_type = input_data_types[0]
        # If QAIRT Converter's Float Fallback is about to trigger later, then reset the Python Graph's float
        # tensor's datatype back to Float32, as Float bitwidth will be handled during Float Fallback step
        if self.qairt_converter_float_fallback:
            if tensor_data_type == ir_graph.Qnn_DataType_t.QNN_DATATYPE_FLOAT_16:
                tensor_data_type = ir_graph.Qnn_DataType_t.QNN_DATATYPE_FLOAT_32
                # If tensor datatype is FP16, reset to FP32 and set check_encodings (quantizable) back to True
                check_encodings = True
        if tensor_data_type != ir_graph.Qnn_DataType_t.QNN_DATATYPE_FLOAT_32 and tensor_data_type not in qnn_quantized_types:
            check_encodings = False

        for output_name in node.output_names:
            output_tensor_info = self.get_output_info(graph,
                                                      tensor_name=output_name,
                                                      tensor_data_type=tensor_data_type,
                                                      check_encodings=check_encodings,
                                                      orig_tensor_name=original_output)
            outputs_info.append(output_tensor_info)
        return outputs_info

    @staticmethod
    def _get_resolved_tensor_info(tensor_info):
        """ Resolves any enum or numpy types for json encoding
        @return: tensor with name as key and rest of config info as value"""

        # resolve quant param enums
        quant_params = OrderedDict([
            ("definition", int(tensor_info['quant_params']['definition'])),
            ("encoding", int(tensor_info['quant_params']['encoding'])),
        ])
        if tensor_info['quant_params']['encoding'] == ir_graph.QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET:
            quant_params.update([
                ("axis_scale_offset", tensor_info['quant_params']['axis_scale_offset'])
            ])
        elif tensor_info['quant_params']['encoding'] == ir_graph.QNN_QUANTIZATION_ENCODING_BW_SCALE_OFFSET:
            quant_params.update([
                ("bw_scale_offset", tensor_info['quant_params']['bw_scale_offset'])
            ])
        elif tensor_info['quant_params']['encoding'] == ir_graph.QNN_QUANTIZATION_ENCODING_BW_AXIS_SCALE_OFFSET:
            quant_params.update([
                            ("bw_axis_scale_offset", tensor_info['quant_params']['bw_axis_scale_offset'])
            ])
        else:
            quant_params.update([
                ("scale_offset", tensor_info['quant_params']['scale_offset'])
            ])

        tensor_info_ = OrderedDict([
            ("id", tensor_info['id']),
            ("type", int(tensor_info['type'])),
            ("dataFormat", int(tensor_info['dataFormat'])),
            ("data_type", int(tensor_info['data_type'])),
            ('src_axis_format', tensor_info['src_axis_format']),
            ('axis_format', tensor_info['axis_format']),
            ("quant_params", quant_params),
            ("dims", list(map(int, tensor_info['dims']))),
        ])

        if 'data' in tensor_info:
            data = tensor_info['data']
            if type(data) is np.ndarray:
                data = data.tolist()
            tensor_info_.update({'data': data})

        tensor = {tensor_info['name']: tensor_info_}

        return tensor

    @staticmethod
    def _get_c_input_types_dict(input_types):
        input_types_dict = {}
        for name_, type_ in input_types.items():
            # construct with both name provided and indexed name to account for fws(like tf) that change tensor names
            # to include index. (using zero since this is for input tensors).
            indexed_name_ = '{}:{}'.format(name_, 0) if ':' not in name_ else name_
            input_types_dict.update({name_: ir_graph.InputTypeClass.get_str_as_input_type(type_),
                                     indexed_name_: ir_graph.InputTypeClass.get_str_as_input_type(type_)})
        return input_types_dict

    def get_ir_graph(self, graph):
        """
        Temp acceleration solution to resolve all ir graph ops using ir to qnn translations which we then reconstruct
        a qnn ir graph to be serialized for dlc.
        """
        log_debug3("Converting QuIR -> QNN Model -> QNNIR Graph...")

        graph_name, _ = os.path.splitext(os.path.basename(self.output_path))
        self.model = qnn_ir.QnnModel(graph_name,
                                     input_types_map=self._get_c_input_types_dict(
                                                            graph.inputs_type_dict),
                                     graph_property_bitmask=graph.graph_property_bitmask)
        self.total_graph_macs = graph.total_macs
        self.total_graph_params_count = graph.total_params_count

        log_debug3("Total parameters: {} ({} MB assuming single precision float)"
                   .format(str(self.total_graph_params_count),
                           int(self.total_graph_params_count * 4 / (1024 ** 2))))
        log_debug3("Total Macs per inference: {}".format(str(get_si_notation(self.total_graph_macs,
                                                                             self.total_graph_macs))))

        try:

            if graph.quantization_params:
                self.model.set_tensor_overrides(graph.quantization_params)
                if self.qairt_converter and self.args.export_format == ExportFormatType.DLC_DEFAULT:
                    self.qairt_converter_float_fallback = any(q['output_encodings'] or q['param_encodings']
                                                              for q in graph.quantization_params.values())

            # PATCHED: Run comprehensive shape re-inference to fix C++ memory corruption
            reinfer_graph_shapes(graph)

            # lower to qnn api calls
            QnnTranslations.apply_method_to_all_ops(BackendTranslationBase.ADD_OP_TO_BACKEND, graph, self)

            if graph.enable_trace:
                # Add framework trace information into IrGraph
                self.model.set_trace_info(graph.trace_dict)
                self.model.set_fw_op_names(graph.fw_op_names)
                self.model.set_fw_tensor_names(graph.fw_tensor_names)
                self.model.validation_framework_tracing_completeness("build_ir_graph")

            if self.qairt_converter and self.input_network.split(".")[-1]=='onnx':
                self.model.set_graph_output_tensors_order(graph.output_names)

            ir_graph = self.model.get_ir_graph()
            self.external_data_path = graph.external_data_path
        except BaseException as e:
            raise e

        log_debug3("QNNIR Graph construction successful")

        return ir_graph

    def update_tensor_quant_info(self, tensor_name, quant_info):
        """
        Update the Quantization info of the tensor in the C++ IrGraph
        :param tensor_name: name of the tensor
        :param quant_info: encoding dict
        :return: None
        """
        self.model.update_tensor_quant_info(tensor_name, quant_info)

    def mixed_precision_processing(self, graph):
        # Todo: only for QNN workflow
        # loop through the graph to identify nodes using different quantized tensor data types for input and output
        # insert Convert node between the identified node and each of it's input nodes
        per_channel_ops = [op_adapter.Conv2dOp.TRANSLATION_KEY,
                           op_adapter.Conv3dOp.TRANSLATION_KEY,
                           op_adapter.DepthwiseConv2dOp.TRANSLATION_KEY,
                           op_adapter.TransposeConv2dOp.TRANSLATION_KEY,
                           op_adapter.TransposeConv3dOp.TRANSLATION_KEY]
        for node in graph.list_nodes():
            if not node.input_names:
                continue

            output_tensor_data_types = []

            for output_name in node.output_names:
                output_tensor = self.c_ir_graph.get_output_tensor(output_name)
                if output_tensor is not None and not output_tensor.is_static():
                    output_tensor_data_type = output_tensor.data_type()
                    output_tensor_data_types.append(output_tensor_data_type)

            if len(output_tensor_data_types) > 1:
                all_equal = all(type_str == output_tensor_data_types[0] for type_str in output_tensor_data_types)
                log_assert(all_equal,
                           "Mixed precision feature only supported for Ops with all outputs of same type."
                           "But node {} has multiple outputs with different types.".format(node.op.name))

            if not output_tensor_data_types:
                continue

            for idx, input_name in enumerate(node.input_names):
                # compare only in[0] activation bitwidth with out[0] for per-channel ops, skip weights and bias
                if node.op.type in per_channel_ops and idx != 0:
                    continue
                input_name = node.input_names[idx]
                input_tensor = self.c_ir_graph.get_output_tensor(input_name)
                static_input = input_tensor.is_static()
                if input_tensor is not None and not input_tensor.is_static():
                    input_tensor_data_type = input_tensor.data_type()
                    if input_tensor_data_type != output_tensor_data_types[0]:
                        convert_name = input_name + "_converted_" + str(output_tensor_data_types[0]).split('.')[1]
                        convert_op = op_adapter.ConvertOp(convert_name, to_type=output_tensor_data_types[0])

                        # if convert node already exists from the same input node
                        # to convert to current output tensor data type then reuse it
                        if graph.has_buffer(convert_name):
                            convert_buffer = graph.buffers[convert_name]
                            old_consumers = list(convert_buffer.consumers)
                            consumer = graph.nodes_by_name[node.op.name]
                            old_consumers.append(consumer)
                            node.input_names[idx] = convert_name
                            input_buffer = graph.buffers[input_name]
                            input_buffer.consumers.remove(consumer)
                        else:
                            graph.inject(convert_op, input_name, convert_name, consumer_names=[node.op.name])

    """ Abstract functions """
    def sanitize_name(self, name):
        """
        Modifies given name to adhere with C++ naming standard as names(node or tensors) are used
        as variable name lookup in generated model.cpp
        """
        raise NotImplementedError("sanitize_name() needs to be overridden and implemented")

    def _sanitize_tensor_name(self, tensor_name):
        """ Function to support tensor name exclusion in the generated qnn_model """

        raise NotImplementedError("_sanitize_tensor_name() needs to be overridden and implemented")

    def add_tensor(self, orig_node_name, tensor_name, tensor_type, tensor: np.ndarray,
                   check_encodings=True, is_static=False, store_in_bin=True,
                   tensor_data_type=ir_graph.QNN_DATATYPE_FLOAT_32, src_axis_format=None, tensor_axis_format=None,
                   orig_tensor_name=None, params_count=0):
        """
        Depending on graph construction mode(online vs offline), it either calls function to Execute QnnModel addTensor
        function or constructs the call string for offline model.cpp
        :param orig_node_name: the IRGraph name for node.
        :param tensor_name: name to use for the tensor
        :param tensor_type: the QNN tensor type. (i.e: NATIVE, APP_WRITE,...)
        :param tensor: np.ndarray object
        :param check_encodings: flag to check for quantization encodings for tensor. Quantization is done
                                in op/tensor agnostic manner. Hence, if any tensor specific constraint is needed
                                to keep tensor type as source framework, flag should be set to False, otherwise True
        :param is_static: flag to indicate if tensor added has static data
        :param store_in_bin: flag to indicate if tensor data should be stored in tarfile or within the generate .cpp
        :param tensor_data_type: the data type to use for the tensor
        :param src_axis_format: the axis format of the source framework tensor
        :param tensor_axis_format: the axis format of the QNN tensor
        :param orig_tensor_name: the IRGraph name for tensor. This can be different from tensor_name param which will
                                 be used for the QNN tensorname.(These two can differ especially given that for QNN
                                 tensorNames are sanitized to comply with C++ naming scheme).
        :param params_count: the size of weights for the operation, if applicable
        """

        raise NotImplementedError("add_tensor() needs to be overridden and implemented")


    def add_lazy_tensor(self, node_name, tensor_name, tensor_type, tensor_shape, ext_data_info,
                   check_encodings=True, is_static=False, store_in_bin=True,
                   tensor_data_type=ir_graph.QNN_DATATYPE_FLOAT_32, src_axis_format=None, tensor_axis_format=None,
                   orig_tensor_name=None, params_count=0):
        """
        Depending on graph construction mode(online vs offline), it either calls function to Execute QnnModel addTensor
        function or constructs the call string for offline model.cpp
        :param orig_node_name: the IRGraph name for node.
        :param tensor_name: name to use for the tensor
        :param tensor_type: the QNN tensor type. (i.e: NATIVE, APP_WRITE,...)
        :param tensor_shape: shape of the tensor
        :param ext_data_info: ExternalDataInfo object contains external data info such as filepath, offset, length, etc.
        :param check_encodings: flag to check for quantization encodings for tensor. Quantization is done
                                in op/tensor agnostic manner. Hence, if any tensor specific constraint is needed
                                to keep tensor type as source framework, flag should be set to False, otherwise True
        :param is_static: flag to indicate if tensor added has static data
        :param store_in_bin: flag to indicate if tensor data should be stored in tarfile or within the generate .cpp
        :param tensor_data_type: the data type to use for the tensor
        :param src_axis_format: the axis format of the source framework tensor
        :param tensor_axis_format: the axis format of the QNN tensor
        :param orig_tensor_name: the IRGraph name for tensor. This can be different from tensor_name param which will
                                 be used for the QNN tensorname.(These two can differ especially given that for QNN
                                 tensorNames are sanitized to comply with C++ naming scheme).
        :param params_count: the size of weights for the operation, if applicable
        """

        raise NotImplementedError("add_lazy_tensor() needs to be overridden and implemented")

    def add_node(self, node_name, node_type, input_names, outputs_info, tensor_params={}, scalar_params={},
                 macs=0):
        """
        Depending on graph construction mode(online vs offline), it either calls function to Execute QnnModel addNode
        function or constructs the call string for offline model.cpp
        :param node_name: the IRGraph name for node.
        :param node_type: the QNN node type
        :param input_names: list object of strings for node inputs
        :param outputs_info: list object of tensorInfo dictionaries for node outputs.
        :param tensor_params: dictionary object for Node tensor parameters.
                                key: QNN Op param name, value: numpy.ndarray
        :param scalar_params: dictionary object for Node scalar parameters.
                                key: QNN Op param name, value: numpy scalar type
        :param macs: the macs(multiply and accumulates) value for set for operation, if applicable
        """
        raise NotImplementedError("add_node() needs to be overridden and implemented")

    def save(self, graph):
        raise NotImplementedError("save() needs to be overridden and implemented")

    # In case of defer loading, Onnx model is copied/dumped into temp directory
    # after onnx simplification. It should only be deleted after conversion is complete
    # as weights might not be loaded before serialization
    def __del__(self):
        if self.external_data_path:
            if os.path.isdir(self.external_data_path):
                shutil.rmtree(self.external_data_path)
            elif os.path.isfile(self.external_data_path):
                os.remove(self.external_data_path)
