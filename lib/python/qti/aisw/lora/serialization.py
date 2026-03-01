# ==============================================================================
#
#  Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
#  All rights reserved.
#  Confidential and Proprietary - Qualcomm Technologies, Inc.
#
# ==============================================================================

import numpy as np
import os
import json
import copy
import yaml
from enum import Enum
import onnx
import sys
from safetensors.numpy import load_file, save_file
from .helpers import (open_and_load_json, create_encoding_map, get_encodings,
                      create_base_graph_name, validate_file_path, apply_safetensors_to_onnx, calculate_delta_offset)
from qti.aisw.converters.common.converter_ir.op_graph import QuantUpdatableMode
from qti.aisw.converters.common.tensor_transforms.transform_manager import TransformManager
from qti.aisw.converters.common.tensor_transforms.operator import Operator
from qti.aisw.converters.common.utils.converter_utils import (
    log_debug, log_warning, log_info, log_assert, log_error)


class EncodingVersion(Enum):
    ENCODING_VERSION_V1 = "0.6.1"
    ENCODING_VERSION_V2 = "1.0.0"


class DefaultEncoding(object):
    """
    This class contains the default values for all fields related to encoding.
    These min/max values will be used as encodings of weights and activation tensors(zero tensor)
    of the inactive lora branches.
    """
    MAX = 0.0039061307907104492
    MIN = -0.00390625

    @staticmethod
    def get_scale_offset(quant_info):
        scale, offset = calculate_delta_offset(
            DefaultEncoding.MIN,
            DefaultEncoding.MAX,
            quant_info.bitwidth,
            quant_info.is_symmetric,
            False
        )
        return scale, offset


class EncodingGenerator(object):

    def __init__(self, attach_point_info_map, max_rank_attach_point_map, base_lora_alpha_encoding=None):
        """
        This class handles the generation of the updated use case encoding
        for concurrences (including base concurrency).
        :param attach_point_info_map: A dictionary mapping attach point names to AttachPointInfo objects
        :param max_rank_attach_point_map: A dictionary mapping attach point names to MaxRankAttachPoint objects
        :param base_lora_alpha_encoding: Encoding for lora alpha for base concurrency.
        """
        self.attach_point_info_map = attach_point_info_map
        self.max_rank_attach_point_map = max_rank_attach_point_map
        self.base_lora_alpha_encoding = base_lora_alpha_encoding

    @staticmethod
    def _get_default_weight_encoding_dict_v1(num_channels, quant_info):
        """
        Function to create the default per channel weight encodings for version 1.
        :param num_channels: number of channels
        :param quant_info: QuantInfo object
        :return: a list containing encoding for every channel.
        """
        scale, offset = DefaultEncoding.get_scale_offset(quant_info)
        default_weight_encoding_dict = {
            "bitwidth": quant_info.bitwidth,
            "dtype": quant_info.dtype.lower(),
            "is_symmetric": str(quant_info.is_symmetric),
            "max": DefaultEncoding.MAX,
            "min": DefaultEncoding.MIN,
            "offset": offset,
            "scale": scale
        }
        per_channel_encoding = [default_weight_encoding_dict for _ in range(num_channels)]
        return per_channel_encoding

    @staticmethod
    def _get_default_weight_encoding_dict_v2(name, num_channels, quant_info):
        """
        Function to create the default per channel weight encodings for version 2.
        :param name: name of the tensor
        :param num_channels: number of channels
        :param quant_info: QuantInfo object
        :return: a list containing encoding for every channel.
        """
        scale, offset = DefaultEncoding.get_scale_offset(quant_info)
        per_channel_encoding = {
            "bw": quant_info.bitwidth,
            "dtype": quant_info.dtype.upper(),
            "enc_type": "PER_CHANNEL",
            "is_sym": str(quant_info.is_symmetric),
            "name": name,
            "offset": [offset]*num_channels,
            "scale": [scale]*num_channels
        }
        return per_channel_encoding


    @staticmethod
    def _get_default_weight_encoding(name, num_channels, version, quant_info):
        """
        Function to create the default per channel weight encodings.
        :param name: name of the tensor
        :param num_channels: number of channels
        :param version: encoding version
        :param quant_info: QuantInfo object
        :return: Default Encoding Value
        """
        if EncodingGenerator.is_version_v2(version):
            per_channel_encoding = EncodingGenerator._get_default_weight_encoding_dict_v2(name, num_channels, quant_info)
        else:
            per_channel_encoding = EncodingGenerator._get_default_weight_encoding_dict_v1(num_channels, quant_info)
        return per_channel_encoding

    @staticmethod
    def _get_default_activations_encoding(name, version, quant_info):
        """
        Function to create the default activation encodings.
        :param name: name of the tensor
        :param version: encoding version
        :param quant_info: QuantInfo object
        :return:  a list containing one dict which represents activation encoding.
        """
        scale, offset = DefaultEncoding.get_scale_offset(quant_info)
        if EncodingGenerator.is_version_v2(version):
            activation_encoding = {
                "bw": quant_info.bitwidth,
                "dtype": quant_info.dtype.upper(),
                "enc_type": "PER_TENSOR",
                "is_sym": str(quant_info.is_symmetric),
                "name": name,
                "offset": [
                    offset
                ],
                "scale": [
                    scale
                ]
            }
        else:
            activation_encoding = [{
                "bitwidth": quant_info.bitwidth,
                "dtype": quant_info.dtype.lower(),
                "is_symmetric": str(quant_info.is_symmetric),
                "max": DefaultEncoding.MAX,
                "min": DefaultEncoding.MIN,
                "offset": offset,
                "scale": scale
            }]
        return activation_encoding

    @staticmethod
    def get_version(encodings):
        """
        Get the encoding version from the encoding dictionary.
        :param encodings: encoding dictionary
        :return: version of the encoding
        """

        if "version" in encodings:
            if encodings["version"] == "1.0.0":
                version = EncodingVersion.ENCODING_VERSION_V2
            elif encodings["version"] == "0.6.1":
                version = EncodingVersion.ENCODING_VERSION_V1
            else:
                log_error("Invalid Encoding Version: Got {}, Supported Version {}".
                          format(encodings["version"], ["1.0.0", "0.6.1"]))
        else:
            version = EncodingVersion.ENCODING_VERSION_V1
        return version

    @staticmethod
    def is_version_v2(version):
        """
        Check whether the specified encoding version is version 1 or version 2.
        :param version: String specifying version of the encoding
        :return: True if the version is version 1 or version 2
        """
        if version == EncodingVersion.ENCODING_VERSION_V2:
            return True
        return False

    def _generate_tensor_mapping(self, concurrency_info):
        """
        Generate mapping of the lora tensor for this concurrency where key is name of the lora tensor in the
        concurrency graph and the value is the name of the tensor in the max concatenated graph.
        :param concurrency_info: A concurrency info object
        :return: A dict mapping original tensor name to its corresponding name in the max concatenated graph.
        """

        tensor_mapping = {}
        concurrency_name = concurrency_info.name
        for attach_point_name in concurrency_info.attach_point_names:
            attach_point_info = self.attach_point_info_map[attach_point_name]
            max_rank_attach_point = self.max_rank_attach_point_map[attach_point_name]
            original_tensor_names = attach_point_info.tensor_names[concurrency_name]
            updated_tensor_names = max_rank_attach_point.lora_tensor_names
            tensor_mapping[original_tensor_names.lora_a_weight_name] = updated_tensor_names.lora_a_weight_name
            tensor_mapping[original_tensor_names.lora_a_act] = updated_tensor_names.lora_a_act
            tensor_mapping[original_tensor_names.mul_scale] = updated_tensor_names.mul_scale
            tensor_mapping[original_tensor_names.mul] = updated_tensor_names.mul
            tensor_mapping[original_tensor_names.lora_b_weight_name] = updated_tensor_names.lora_b_weight_name
            tensor_mapping[original_tensor_names.lora_b_act] = updated_tensor_names.lora_b_act
            tensor_mapping[original_tensor_names.add] = updated_tensor_names.add
            tensor_mapping[original_tensor_names.attach_point_act] = updated_tensor_names.attach_point_act

        return tensor_mapping

    def is_attach_point_tensor(self, tensor_name):
        """
        Return whether the tensor is a base graph tensor or not
        :param tensor_name: name of the tensor
        :return: True if the tensor is a base graph tensor, otherwise false
        """
        # Check whether the tensor contains base_layer substring.
        # In concurrency graph, base_layer is added in the name of the attach point nodes and tensor.
        if tensor_name != create_base_graph_name(tensor_name):
            return True
        return False


    def _update_names(self, encodings, tensor_mapping):
        """
        Update names of the lora branches in the encoding dict based on the provided mapping.
        :param encodings: Encoding Dictionary
        :param tensor_mapping: A dictionary mapping tensor name to the tensor name in the max concatenated graph.
        :return: Updated Encoding dictionary.
        """

        def update_encoding_dict(encoding_dict, original_encoding_dict):
            # update param encodings dictionary
            for tensor_name in original_encoding_dict:
                updated_tensor_name = tensor_name
                # Check whether the tensor is a lora branch tensor or attach point tensor.
                # If it is a lora branch tensor, then it should be present in the tensor mapping.
                if tensor_name in tensor_mapping:
                    updated_tensor_name = tensor_mapping[tensor_name]
                # Check whether the tensor contains attach point tensor.
                elif self.is_attach_point_tensor(tensor_name):
                    # update the name with the name in the base_graph.
                    # In concurrency graph, base_layer is added in the name of the attach point nodes and tensors.
                    # We need to update the name in the encoding after removing base_layer substring from the
                    # tensor name since in the max graph names are according to the base graph.
                    updated_tensor_name = create_base_graph_name(tensor_name)
                if tensor_name != updated_tensor_name:
                    encoding_dict[updated_tensor_name] = encoding_dict[tensor_name]
                    # this check is for version 2 encoding dictionary where "name" field is present inside dictionary
                    if "name" in encoding_dict[updated_tensor_name]:
                        encoding_dict[updated_tensor_name]["name"] = updated_tensor_name
                    # Delete the older tensor name entry from the encoding dictionary
                    del encoding_dict[tensor_name]

        # create a copy of the original encoding.
        updated_encodings = copy.deepcopy(encodings)

        # Update weight encoding names
        update_encoding_dict(updated_encodings["param_encodings"], encodings["param_encodings"])

        # Update weight encoding names
        update_encoding_dict(updated_encodings["activation_encodings"], encodings["activation_encodings"])

        return updated_encodings

    def _update_lora_a_weight_encoding(self, updated_encodings, concurrency_info):
        """
        Update the encoding of the Lora A conv weight in the encoding dictionary to
        align it to the max concatenated graph.
        For example, Support the number of channels in the encoding is m and
        number of channels in the graph is n.
        If these are not equal (m != n), then pad or trim the encoding to make it equal to n channels.
        Note: This function updates the encoding in place. It does not return anything.
        :param updated_encodings: Encoding dictionary
        :param concurrency_info: A Concurrency info object.
        :return: None
        """

        def update_weight_encoding_value_v1(encoding, max_rank, quant_info):
            # For lora A weight, num of channels in the concurrency graph may not be equal to the max rank.
            # If the max rank is greater than the number of channel, then pad the per channel encoding
            # to make it equal to the max rank.
            # If the max rank is less than the rank, then take the initial max rank
            if len(encoding) > 1:
                if max_rank > len(encoding):
                    remaining_channels = max_rank - len(encoding)
                    pad_encoding_values = self._get_default_weight_encoding_dict_v1(remaining_channels, quant_info)
                    encoding = encoding + pad_encoding_values
                else:
                    encoding = encoding[:max_rank]
            return encoding

        def update_weight_encoding_value_v2(encoding, max_rank, quant_info):
            enc_type = encoding['enc_type']
            if enc_type == 'PER_CHANNEL':
                # For lora A weight, num of channels in the concurrency graph may not be equal to the max rank.
                # If the max rank is greater than the number of channel, then pad scale and offset with default values
                # If the max rank is less than the rank, then take the initial max rank values from
                # both scale and offset
                if max_rank > len(encoding['scale']):
                    scale, offset = DefaultEncoding.get_scale_offset(quant_info)
                    remaining_channels = max_rank - len(encoding['scale'])
                    encoding['scale'] = encoding['scale'] + [scale]*remaining_channels
                    encoding['offset'] = encoding['offset'] + [offset]*remaining_channels
                else:
                    encoding['scale'] = encoding['scale'][:max_rank]
                    encoding['offset'] = encoding['offset'][:max_rank]
            elif enc_type == "PER_TENSOR":
                pass
            else:
                raise ValueError("Unsupported enc_type {}".format(enc_type))

            return encoding

        version = self.get_version(updated_encodings)
        for attach_point_name in concurrency_info.attach_point_names:
            attach_point_info = self.attach_point_info_map[attach_point_name]
            max_rank_attach_point = self.max_rank_attach_point_map[attach_point_name]
            updated_tensor_names = max_rank_attach_point.lora_tensor_names
            lora_a_weight = updated_tensor_names.lora_a_weight_name
            max_rank = attach_point_info.max_rank
            quant_info = attach_point_info.lora_quant_info.lora_a_weight
            lora_weight_encoding = updated_encodings['param_encodings'][lora_a_weight]
            # Update the Lora A weight encoding in the encoding dict.
            if lora_a_weight in updated_encodings['param_encodings']:
                if self.is_version_v2(version):
                    updated_lora_weight_encoding = update_weight_encoding_value_v2(lora_weight_encoding, max_rank, quant_info)
                else:
                    updated_lora_weight_encoding = update_weight_encoding_value_v1(lora_weight_encoding, max_rank, quant_info)

            updated_encodings['param_encodings'][lora_a_weight] = updated_lora_weight_encoding

    def _update_encodings_with_default_values(self, encodings, max_rank_attach_point, version):
        """
        Update the encoding dict with default weight and activation encoding for all
        the lora branch tensors (activation and weights).
        For add node, copy the encoding from the preceding conv node in the main branch.
        Note: This function updates the encoding in place. It does not return anything.
        :param encodings: Encodings dictionary
        :param max_rank_attach_point: A MaxRankAttachPoint object.
        :param version: encoding version (Encoding_VERSION_V1 or ENCODING_VERSION_V2)
        :return: None.
        """
        # Num of output channels. It is required for per channel quantization
        if max_rank_attach_point.op.op_type == 'Conv':
            num_channels_lora_a = max_rank_attach_point.lora_a_weight_shape[0]
            num_channels_lora_b = max_rank_attach_point.lora_b_weight_shape[0]
        elif max_rank_attach_point.op.op_type == "MatMul":
            num_channels_lora_a = max_rank_attach_point.lora_a_weight_shape[1]
            num_channels_lora_b = max_rank_attach_point.lora_b_weight_shape[1]
        else:
            raise ValueError("Invalid Attach Point {} : "
                             "op_type for attach_point should be Conv or MatMul but got {}".
                             format(max_rank_attach_point.op.name, max_rank_attach_point.op.op_type))

        # The output of the attach point is one of the input of the add node
        attach_point_output_name = max_rank_attach_point.op.output[0]
        lora_tensor_names = max_rank_attach_point.lora_tensor_names
        lora_quant_info = self.attach_point_info_map[max_rank_attach_point.op.name].lora_quant_info
        lora_a_weight_name = lora_tensor_names.lora_a_weight_name
        encodings["param_encodings"][lora_a_weight_name] = self._get_default_weight_encoding(lora_a_weight_name,
                                                                                             num_channels_lora_a,
                                                                                             version,
                                                                                             lora_quant_info.lora_a_weight)
        lora_b_weight_name = lora_tensor_names.lora_b_weight_name
        encodings["param_encodings"][lora_b_weight_name] = self._get_default_weight_encoding(lora_b_weight_name,
                                                                                             num_channels_lora_b,
                                                                                             version,
                                                                                             lora_quant_info.lora_b_weight)
        lora_a_act = lora_tensor_names.lora_a_act
        encodings["activation_encodings"][lora_a_act] = self._get_default_activations_encoding(lora_a_act, version, lora_quant_info.lora_a_act)
        lora_b_act = lora_tensor_names.lora_b_act
        encodings["activation_encodings"][lora_b_act] = self._get_default_activations_encoding(lora_b_act, version, lora_quant_info.lora_b_act)
        mul_output = lora_tensor_names.mul
        encodings["activation_encodings"][mul_output] = self._get_default_activations_encoding(mul_output, version, lora_quant_info.mul)

        # Copy the encoding of the output of the conv node (or input of the add node) to the output of the add node
        if attach_point_output_name in encodings["activation_encodings"]:
            encodings["activation_encodings"][lora_tensor_names.add] = copy.deepcopy(encodings["activation_encodings"][attach_point_output_name])
            if "name" in encodings["activation_encodings"][lora_tensor_names.add]:
                encodings["activation_encodings"][lora_tensor_names.add]["name"] = lora_tensor_names.add
        elif lora_tensor_names.add in encodings["activation_encodings"]:
            # If this attach point is at the end of the graph, then the
            # output encoding of add node may be present in the encodings file.
            # Therefore, copy it to the convolution output.
            encodings["activation_encodings"][attach_point_output_name] = copy.deepcopy(encodings["activation_encodings"][lora_tensor_names.add])
            if "name" in encodings["activation_encodings"][attach_point_output_name]:
                encodings["activation_encodings"][attach_point_output_name]["name"] = attach_point_output_name

    def _add_lora_alpha_input_encoding(self, encodings, concurrency_info):
        """
        Add encoding of the lora_alpha input vector in the  specified concurrency.
        Note: This function updates the encoding in place. It does not return anything.
        :param encodings: Encoding Dictionary
        :param concurrency_info: A Concurrency Info object.
        :return: None
        """

        lora_alpha = "lora_alpha"
        lora_alpha_encoding = None
        if concurrency_info.is_base():
            # For base concurrency, use the `base_lora_alpha_encoding` provided in the constructor
            if self.base_lora_alpha_encoding is not None:
                lora_alpha_encoding = self.base_lora_alpha_encoding
        else:
            # lora_alpha encoding is same as the encoding of mul scale of any lora branch.
            if len(concurrency_info.attach_point_names) >= 1:
                attach_point_name = concurrency_info.attach_point_names[0]
                attach_point_info = self.attach_point_info_map[attach_point_name]
                mul_scale = attach_point_info.tensor_names[concurrency_info.name].mul_scale
                if mul_scale in encodings['activation_encodings']:
                    lora_alpha_encoding = copy.deepcopy(encodings['activation_encodings'][mul_scale])
                    log_debug("Mul Scale encoding of the attach point {} is used as encodings of "
                              "lora_alpha for the use-case {}".format(attach_point_name, concurrency_info.name))

        if lora_alpha_encoding is not None:
            encodings['activation_encodings'][lora_alpha] = lora_alpha_encoding
            if "name" in encodings['activation_encodings'][lora_alpha]:
                encodings['activation_encodings'][lora_alpha]['name'] = lora_alpha
        else:
            log_warning("lora_alpha encoding not found for the use-case {}, lora mul_scale encoding "
                        "was not provided.".format(concurrency_info.name))

    def _add_default_values(self, encodings, concurrency_info):
        """
        Add default encodings for the Lora branches which are not the part of the specified concurrency.
        Note: This function updates the encoding in place. It does not return anything.
        :param encodings: Encoding Dictionary
        :param concurrency_info: A Concurrency Info object.
        :return: None
        """
        version = self.get_version(encodings)
        for attach_point_name in self.max_rank_attach_point_map:
            # Only add the default values if the attach-point is not the part of the concurrency
            if attach_point_name not in concurrency_info.attach_point_names:
                max_rank_attach_point = self.max_rank_attach_point_map[attach_point_name]
                self._update_encodings_with_default_values(encodings, max_rank_attach_point, version)

    def generate_encodings_for_concurrency(self, encodings, concurrency_info):
        """
        Generate new encoding dict for the given concurrency
        :param encodings: Use case encoding
        :param concurrency_info: A concurrency info object
        :return: use-case encodings for max-rank graph
        """

        # change the encoding v2 dictionary into a map to easy look up and make it aligned to v1.
        version = self.get_version(encodings)
        if self.is_version_v2(version):
            encodings = create_encoding_map(encodings)

        # Step 1: Create tensor mapping of the lora branch tensors for the given concurrency
        tensor_mapping = self._generate_tensor_mapping(concurrency_info)

        # step 2: Add lora_alpha input encoding in the encoding dict
        self._add_lora_alpha_input_encoding(encodings, concurrency_info)

        # Step 3: Update lora tensor names in the concurrency encoding using the tensor mapping
        # create in the first step.
        updated_encodings = self._update_names(encodings, tensor_mapping)

        # Step 4: Update Lora A weight encoding in the concurrency encoding
        self._update_lora_a_weight_encoding(updated_encodings, concurrency_info)

        # Step 5: Add default encoding for the lora branches which are not the part of the given concurrency
        self._add_default_values(updated_encodings, concurrency_info)

        # change the encoding dict in original v2 format
        if self.is_version_v2(version):
            updated_encodings = get_encodings(updated_encodings)

        return updated_encodings


class TensorNamesSerializer(object):
    def __init__(self, max_rank_attach_point_map, quant_updatable_mode):
        self.max_rank_attach_point_map = max_rank_attach_point_map
        self.quant_updatable_mode = quant_updatable_mode

    def generate_tensor_names(self):
        def get_indices():
            indices = []
            for attach_point in self.max_rank_attach_point_map.values():
                indices_tensor_name = attach_point.alpha_separation_gather_indices_tensor_name
                indices.append(indices_tensor_name)
            return indices

        def get_weights():
            weights = []
            for attach_point in self.max_rank_attach_point_map.values():
                attach_point_tensors_names = attach_point.lora_tensor_names
                weights.append(attach_point_tensors_names.lora_a_weight_name)
                weights.append(attach_point_tensors_names.lora_b_weight_name)
            return weights

        def get_activations():
            activations = []
            for attach_point in self.max_rank_attach_point_map.values():
                attach_point_tensors_names = attach_point.lora_tensor_names
                activations.append(attach_point_tensors_names.mul)
                activations.append(attach_point_tensors_names.lora_a_act)
                activations.append(attach_point_tensors_names.lora_b_act)
            return activations

        if self.quant_updatable_mode in [QuantUpdatableMode.NONE, QuantUpdatableMode.ALL]:
            return get_weights() + get_indices()
        elif self.quant_updatable_mode == QuantUpdatableMode.ADAPTER_ONLY:
            return get_weights() + get_indices() + get_activations()
        else:
            raise RuntimeError("Invalid quant_updatable_mode: {}".format(self.quant_updatable_mode))

    def save_tensor_names(self, path):
        tensor_names = self.generate_tensor_names()
        with open(path, 'w') as tensor_name_file:
            for name in tensor_names:
                tensor_name_file.write(f"{name}\n")
        log_info("Lora tensor name list saved at {}".format(path))


class EncodingSerializer(object):
    def __init__(self,
                 concurrency_infos,
                 attach_point_info_map,
                 max_rank_attach_point_map,
                 quant_updatable_mode,
                 output_dir):
        self.concurrency_infos = concurrency_infos
        self.attach_point_info_map = attach_point_info_map
        self.max_rank_attach_point_map = max_rank_attach_point_map
        self.output_dir = output_dir
        self.quant_updatable_mode = quant_updatable_mode
        self.concurrency_encodings_file_path = {}
        self.none_quant_encodings = None
        self.is_lora_alpha_updateable = False
        self.base_lora_alpha_encoding = None
        self.__check_alpha_updateable()
        self.encoding_generator = EncodingGenerator(
            self.attach_point_info_map,
            self.max_rank_attach_point_map,
            self.base_lora_alpha_encoding
        )

    def __check_alpha_updateable(self, threshold=None):
        """
        Determine if `lora_alpha` is updatable by verifying if the encodings for `mul_scale` for
        the attach-point vary across use cases.
        :return: None
        """

        def compare_values(value1, value2, threshold):
            # Compare scalar values based on the given threshold
            if threshold is None:
                return value1 != value2
            return abs(value1 - value2) > threshold

        for concurrency_info in self.concurrency_infos:
            if concurrency_info.is_base():
                base_concurrency = concurrency_info

        # If the encodings is not present for the base graph then skip this step
        if not base_concurrency.quant_overrides:
            return

        mul_scale_encoding = None
        for concurrency_info in self.concurrency_infos:
            if concurrency_info.is_base():
                continue
            attach_point_name = concurrency_info.attach_point_names[0]
            attach_point_info = self.attach_point_info_map[attach_point_name]
            lora_tensor_names = attach_point_info.tensor_names[concurrency_info.name]
            mul_scale = lora_tensor_names.mul_scale
            encodings = open_and_load_json(concurrency_info.quant_overrides)
            if encodings["version"] == "1.0.0":
                encodings = create_encoding_map(encodings)
            current_mul_scale_encodings = None

            # Extract the encoding of the mul scale
            if mul_scale in encodings["activation_encodings"]:
                current_mul_scale_encodings = encodings["activation_encodings"][mul_scale]

            if current_mul_scale_encodings is None:
                self.is_lora_alpha_updateable = True
            elif mul_scale_encoding is not None:
                # For version 1.0.0, scale and offset are list with 1 value.
                # For version 0.6.1, scale and offset are scalars.
                if (encodings["version"] == "1.0.0" and (compare_values(mul_scale_encoding['scale'][0], current_mul_scale_encodings['scale'][0], threshold)
                                                         or compare_values(mul_scale_encoding['offset'][0], current_mul_scale_encodings['offset'][0], threshold))):
                    self.is_lora_alpha_updateable = True
                elif (encodings["version"] == "0.6.1"
                      and (compare_values(mul_scale_encoding[0]['scale'], current_mul_scale_encodings[0]['scale'], threshold)
                           or compare_values(mul_scale_encoding[0]['offset'], current_mul_scale_encodings[0]['offset'], threshold))):
                    self.is_lora_alpha_updateable = True

            mul_scale_encoding = current_mul_scale_encodings
            # Mul scale of any attach point from any use-case can be used as the encoding of the lora_alpha
            if current_mul_scale_encodings is not None and self.base_lora_alpha_encoding is None:
                self.base_lora_alpha_encoding = copy.deepcopy(current_mul_scale_encodings)
                if "name" in self.base_lora_alpha_encoding:
                    self.base_lora_alpha_encoding["name"] = "lora_alpha"
                log_debug("Mul Scale encoding of the attach point {} for use case {} is used as "
                          "encodings of lora_alpha for base graph".format(attach_point_name, concurrency_info.name))

        log_debug("Updateable flag is set to {} for lora_alpha input of the base graph".
                  format(self.is_lora_alpha_updateable))

    def get_base_concurrency(self):
        """
        Get the concurrency info for the base use-case.
        :return: A ConcurrencyInfo object.
        """
        for concurrency_info in self.concurrency_infos:
            if concurrency_info.is_base():
                base_concurrency = concurrency_info
        return base_concurrency

    def get_concurrency_info(self, concurrency_name):
        """
        Get the Concurrency info for the given concurrency name
        :param concurrency_name: name of the concurrency
        :return: ConcurrencyInfo object
        """
        for concurrency_info in self.concurrency_infos:
            if concurrency_info.name == concurrency_name:
                return concurrency_info

    def _add_tensor_encodings(self, destination_encodings, source_encodings, weight_tensors=[], activation_tensors=[]):
        """
        Copies the encoding for the specified weight and activation tensors from encoding2 to encoding1.

        :param destination_encodings: The target encoding dictionary where the specified tensors' encodings
        will be copied to.
        :param source_encodings: The source encoding dictionary from which the specified tensors' encodings
        will be copied.
        :param weight_tensors: A list of weight tensor names whose encodings will be copied from
        source_encodings to destination_encodings.
        :param activation_tensors: A list of activation tensor names whose encodings will be copied from
        source_encodings to destination_encodings.
        :return: None
        """
        for tensor_name in activation_tensors:
            destination_encodings['activation_encodings'][tensor_name] = copy.deepcopy(source_encodings['activation_encodings'][tensor_name])
            if "name" in destination_encodings['activation_encodings'][tensor_name]:
                destination_encodings['activation_encodings'][tensor_name]["name"] = tensor_name

        for tensor_name in weight_tensors:
            destination_encodings['param_encodings'][tensor_name] = copy.deepcopy(source_encodings['param_encodings'][tensor_name])
            if "name" in destination_encodings['param_encodings'][tensor_name]:
                destination_encodings['param_encodings'][tensor_name]["name"] = tensor_name

    def generate_none_mode_encoding(self):
        """
        Generate the encoding dict for none quant mode.
        :return: Encoding dict
        """

        # None quant encoding is same across all the concurrency. No need to calculate it again.
        if self.none_quant_encodings is not None:
            return self.none_quant_encodings

        base_concurrency = self.get_base_concurrency()

        base_encodings = open_and_load_json(base_concurrency.quant_overrides)

        if base_encodings["version"] == "1.0.0":
            base_encodings = create_encoding_map(base_encodings)

        # Create a map where the key is the concurrency name and the value is a list of attach points.
        # For each attach point in the values, extract the encoding from the concurrency encoding and
        # add it to the base encoding.
        concurrency_to_attach_point = {}
        for attach_point_name in self.attach_point_info_map:
            attach_point_info = self.attach_point_info_map[attach_point_name]
            if attach_point_info.max_concurrency not in concurrency_to_attach_point:
                concurrency_to_attach_point[attach_point_info.max_concurrency] = [attach_point_name]
            else:
                concurrency_to_attach_point[attach_point_info.max_concurrency].append(attach_point_name)

        for concurrency_name in concurrency_to_attach_point:
            concurrency_info = self.get_concurrency_info(concurrency_name)

            # load usecase encodings
            usecase_encodings = open_and_load_json(concurrency_info.quant_overrides)

            # generate updated encodings for this concurrency
            usecase_encodings = self.encoding_generator.generate_encodings_for_concurrency(
                usecase_encodings,
                concurrency_info
            )

            if base_encodings["version"] == "1.0.0":
                usecase_encodings = create_encoding_map(usecase_encodings)

            for attach_point_name in concurrency_to_attach_point[concurrency_name]:
                max_rank_attach_point = self.max_rank_attach_point_map[attach_point_name]
                lora_tensor_names = max_rank_attach_point.lora_tensor_names
                # Add the encoding of Lora branch tensors from the use-case encodings to the base encodings.
                weight_tensors = [lora_tensor_names.lora_a_weight_name, lora_tensor_names.lora_b_weight_name]
                activation_tensors = [lora_tensor_names.lora_a_act, lora_tensor_names.lora_b_act,
                                      lora_tensor_names.mul, lora_tensor_names.add]
                self._add_tensor_encodings(base_encodings, usecase_encodings, weight_tensors, activation_tensors)

            log_debug("Encodings for the following LoRA branches corresponding are extracted from the use-case {} : "
                      "{}".format(concurrency_name, concurrency_to_attach_point[concurrency_name]))

        # Add lora alpha encoding
        if self.base_lora_alpha_encoding is not None:
            base_encodings["activation_encodings"]["lora_alpha"] = copy.deepcopy(self.base_lora_alpha_encoding)

        if base_encodings["version"] == "1.0.0":
            base_encodings = get_encodings(base_encodings)

        self.none_quant_encodings = base_encodings

        return base_encodings

    def _add_lora_branch_encodings(self, base_encodings, usecase_encodings, concurrency_info):
        """
        Copy the lora branch from updated use case encoding to the base encodings.
        Use case encodings is properly aligner as per the max rank graph and also contains default values.
        :param base_encodings: A dictionary containing base graph encodings
        :param usecase_encodings: A dictionary containing updated use-case encodings
        :param concurrency_info: A ConcurrencyInfo object
        :return: A dict containing final encoding for this concurrency
        """
        if base_encodings["version"] == "1.0.0":
            base_encodings = create_encoding_map(base_encodings)
            usecase_encodings = create_encoding_map(usecase_encodings)

        for attach_point_name in self.attach_point_info_map:
            max_rank_attach_point = self.max_rank_attach_point_map[attach_point_name]
            lora_tensor_names = max_rank_attach_point.lora_tensor_names
            # Add the encoding of Lora branch tensors (lora_a_weight_name, lora_b_weight_name,
            # lora_a_act, lora_b_act, mul_output from the use-case encodings to the base encodings.
            weight_tensors = [lora_tensor_names.lora_a_weight_name, lora_tensor_names.lora_b_weight_name]
            activation_tensors = [lora_tensor_names.lora_a_act, lora_tensor_names.lora_b_act,
                                  lora_tensor_names.mul, lora_tensor_names.add]
            self._add_tensor_encodings(base_encodings, usecase_encodings, weight_tensors, activation_tensors)

            # For default case, use the conv output encoding from the base encodings for lora-add.
            attach_point_output_name = max_rank_attach_point.op.output[0]
            if attach_point_name not in concurrency_info.attach_point_names:
                if attach_point_output_name in base_encodings["activation_encodings"]:
                    base_encodings["activation_encodings"][lora_tensor_names.add] = copy.deepcopy(base_encodings["activation_encodings"][attach_point_output_name])
                    if "name" in base_encodings["activation_encodings"][lora_tensor_names.add]:
                        base_encodings["activation_encodings"][lora_tensor_names.add]["name"] = lora_tensor_names.add

            # If the encoding does not exist for attach point output but exists for add output,
            # then copy the encoding from the add output to the attach point output.
            # This scenario can occur when the attach point is the output node of the graph.
            if lora_tensor_names.add in base_encodings['activation_encodings'] and attach_point_output_name not in base_encodings['activation_encodings']:
                base_encodings["activation_encodings"][attach_point_output_name] = copy.deepcopy(base_encodings["activation_encodings"][lora_tensor_names.add])
                if "name" in base_encodings["activation_encodings"][attach_point_output_name]:
                    base_encodings["activation_encodings"][attach_point_output_name]["name"] = attach_point_output_name

        # Add lora alpha encoding
        if "lora_alpha" in usecase_encodings["activation_encodings"]:
            base_encodings["activation_encodings"]["lora_alpha"] = copy.deepcopy(usecase_encodings["activation_encodings"]["lora_alpha"])

        if base_encodings["version"] == "1.0.0":
            base_encodings = get_encodings(base_encodings)

        return base_encodings

    def generate_encoding_for_all_mode(self, concurrency_info):
        """
        Generate Encodings for the specified Concurrency based for ALL Updateable mode.
        :param concurrency_info: A concurrency info object
        :return: Encoding dict for this use-case.
        """
        # load usecase encodings
        f = open(concurrency_info.quant_overrides)
        usecase_encodings = json.load(f)

        # generate new encodings for this concurrency. This will return a new dictionary
        updated_encodings = self.encoding_generator.generate_encodings_for_concurrency(
            usecase_encodings,
            concurrency_info
        )
        return updated_encodings

    def generate_encoding_for_adapter_only_mode(self, concurrency_info):
        """
        Generate Encodings for the specified Concurrency based for Adapter Only mode.
        :param concurrency_info: A concurrency info object
        :return: Encoding dict for this use-case.
        """
        base_concurrency = self.get_base_concurrency()
        # load usecase encodings
        validate_file_path(concurrency_info.quant_overrides)
        f = open(concurrency_info.quant_overrides)
        usecase_encodings = json.load(f)

        # generate new encodings for this concurrency. This will return a new dictionary
        updated_encodings = self.encoding_generator.generate_encodings_for_concurrency(
            usecase_encodings,
            concurrency_info
        )

        if concurrency_info.is_base():
            return updated_encodings

        # Take the base encoding and add the LoRa branch tensors from the
        # use-case encodings. This ensures that the encodings for the base graph tensors remain
        # consistent across all use cases.
        # This will be the final encoding for this concurrency.
        f = open(base_concurrency.quant_overrides)
        base_encodings = json.load(f)
        updated_encodings = self._add_lora_branch_encodings(base_encodings, updated_encodings, concurrency_info)

        return updated_encodings

    def generate_encoding_for_concurrency(self, concurrency_info):
        """
        Generate Encodings for the specified Concurrency based on the mode.
        :param concurrency_info: A concurrency info object
        :return: Encoding dict for this use-case.
        """
        if self.quant_updatable_mode == QuantUpdatableMode.NONE:
            return self.generate_none_mode_encoding()
        elif self.quant_updatable_mode == QuantUpdatableMode.ALL:
            return self.generate_encoding_for_all_mode(concurrency_info)
        elif self.quant_updatable_mode == QuantUpdatableMode.ADAPTER_ONLY:
            return self.generate_encoding_for_adapter_only_mode(concurrency_info)
        else:
            raise ValueError("Unsupported Quant Updateable Mode: {}".format(self.quant_updatable_mode))

    def serialize(self):
        """
        This method generates and serializes the encoding for the mode specified during instantiation.
        :return: None
        """
        def save_encodings(encodings, concurrency_info):
            if concurrency_info.is_base():
                path = os.path.join(self.output_dir, "base_encodings.json".format(concurrency_info.name))
            else:
                path = os.path.join(self.output_dir, "{}_encodings.json".format(concurrency_info.name))

            with open(path, 'w') as json_file:
                json.dump(encodings, json_file, indent=4)
            self.concurrency_encodings_file_path[concurrency_info.name] = path
            log_info("Encoding file for {} concurrency saved at {}".format(concurrency_info.name, path))

        log_info("Generating Encodings for the {} quant-updateable mode".format(self.quant_updatable_mode.value))

        base_concurrency = self.get_base_concurrency()
        # If the encodings is not present for the base graph then skip the encoding generation step.
        if not base_concurrency.quant_overrides:
            log_info("Quantization overrides have not been provided for the base graph. "
                     "Consequently, encodings will not be generated for any use cases")
            return None

        for concurrency_info in self.concurrency_infos:
            encodings = self.generate_encoding_for_concurrency(concurrency_info)
            save_encodings(encodings, concurrency_info)


class TransformMetadataSerializer(object):
    def __init__(self, concurrency_infos, attach_point_info_map, max_rank_attach_point_map, indices_map, transforms_metadata):
        self.concurrency_infos = concurrency_infos
        self.attach_point_info_map = attach_point_info_map
        self.max_rank_attach_point_map = max_rank_attach_point_map
        self.indices_map = indices_map
        self.transforms_metadata = transforms_metadata
        self.order_suffix = "_stage0"
        self.transform_manager = TransformManager()

    def validate_l2c_metadata(self):
        concurrency_ct = 0
        for concurrency in self.concurrency_infos:
            if concurrency.name != "base":
                concurrency_ct += 1

        if len(self.transform_manager.get_graph_ids()) != concurrency_ct:
            raise ValueError(
                f"Mismatch between transform graphs ({len(graph_ids)}) and concurrency infos ({len(self.concurrency_infos)})"
            )
        return True

    def save_metadata(self, output_path):
        l2c_flag = False
        if self.transforms_metadata:
            # check if transforms metadata is a file path
            if os.path.isfile(self.transforms_metadata):
                l2c_flag = True
                self.transform_manager.load_metadata(self.transforms_metadata)
                self.validate_l2c_metadata()
                for graph_name in self.transform_manager.get_graph_ids():
                    self.transform_manager.remove_graph(graph_name)

        self._add_transforms()
        if l2c_flag:
            self._add_l2c_transforms()
        self.transform_manager.save_metadata(output_path)

    def _add_l2c_transforms(self):
        l2c_metadata_path = self.transforms_metadata
        l2c_manager = TransformManager()
        l2c_manager.load_metadata(self.transforms_metadata)

        graph_concurrency_map = dict()
        for uc_id in self.transform_manager.get_graph_ids():
            uc_graph = self.transform_manager.get_transform_graph(uc_id)
            graph_concurrency_map[uc_graph.concurrency_name] = uc_id

        graph_ids = l2c_manager.get_graph_ids()
        for graph_id in graph_ids:
            graph = l2c_manager.get_transform_graph(graph_id)
            main_graph_id = graph_concurrency_map[graph.concurrency_name]
            for transform in graph.transforms:
                self.transform_manager.add_transform(
                    src_tensors=transform.src_tensors,
                    dest_tensors=transform.dest_tensors,
                    operator=transform.operator,
                    tensor_dtypes=transform.tensor_dtypes,
                    graph_id=main_graph_id
                )

    def _add_transforms(self):
        for concurrency_info in self.concurrency_infos:
            if concurrency_info.name == "base":
                continue
            self.transform_manager.create_transform_graph(concurrency_info.name + self.order_suffix, order_num=0, concurrency_name=concurrency_info.name)
            self._add_usecase_transforms(concurrency_info)

    def _add_usecase_transforms(self, concurrency_info):
        usecase_name = concurrency_info.name

        for attach_point_name, attach_point_info in self.attach_point_info_map.items():
            self._add_lora_weight_transforms(attach_point_name, concurrency_info)
            self._add_indices(attach_point_name, concurrency_info)


    def _add_indices(self, attach_point_name, concurrency_info):
        indices_tensor = self.indices_map[concurrency_info.name].attach_pt_indices[attach_point_name].alpha_indices
        indices_tensor = np.array(indices_tensor)
        indices_tensor_name = self.max_rank_attach_point_map[attach_point_name].alpha_separation_gather_indices_tensor_name
        usecase = concurrency_info.name
        tensor_dtypes_info = {indices_tensor_name: 'int32'}
        self.transform_manager.add_transform(
            src_tensors=[],
            dest_tensors=[f"{indices_tensor_name}"],
            graph_id=concurrency_info.name + self.order_suffix,
            tensor_dtypes=tensor_dtypes_info,
            operator=Operator(
                op_type="Constant",
                attributes={
                    "value_ints":indices_tensor.tolist()[0]
                },
                input_shapes=[],  # Original shape
                output_shapes=[list(indices_tensor.shape)]      # Flattened shape
            )
        )

    def _add_lora_weight_transforms(self, attach_point_name, concurrency_info):
        usecase = concurrency_info.name

        if attach_point_name in concurrency_info.attach_point_names:
            attach_point_info = self.attach_point_info_map[attach_point_name]
            attach_point_adapters = [adapter for adapter in attach_point_info.adapter_names if adapter in concurrency_info.adapter_infos]

            a_transforms, b_transforms = self._get_adapter_transforms(usecase, attach_point_adapters, attach_point_info)
            a_transform, b_transform = self._add_concat_transforms(usecase, a_transforms, b_transforms, attach_point_info)
            a_transform, b_transform = self._add_pad_transforms(usecase, a_transform, b_transform, attach_point_info)
            a_transform, b_transform = self._add_identity_transforms(usecase, a_transform, b_transform, attach_point_info)

        else:
            self._add_zero_tensor(usecase, attach_point_name)

    def _add_zero_tensor(self, usecase, attach_point_name):
        def add_transform(usecase, output_name, output_shape):
            num_of_zero = np.prod(output_shape)
            const_transform = self.transform_manager.add_transform(
                graph_id=usecase + self.order_suffix,
                src_tensors=[],
                dest_tensors=[output_name],
                operator=Operator(
                    op_type="Constant",
                    attributes={
                        "value_floats": [0]*num_of_zero
                    },
                    input_shapes=[],
                    output_shapes=[output_shape]
                )
            )
            return const_transform

        max_rank_attach_point = self.max_rank_attach_point_map[attach_point_name]

        add_transform(
            usecase=usecase,
            output_name=max_rank_attach_point.lora_tensor_names.lora_a_weight_name,
            output_shape=max_rank_attach_point.lora_a_weight_shape
        )

        add_transform(
            usecase=usecase,
            output_name=max_rank_attach_point.lora_tensor_names.lora_b_weight_name,
            output_shape=max_rank_attach_point.lora_b_weight_shape
        )

    def _add_identity_transforms(self, usecase, a_transform, b_transform, attach_point_info):
        def add_transform(usecase, input_transform, output_name):
            identity_transform = self.transform_manager.add_transform(
                graph_id=usecase + self.order_suffix,
                src_tensors=input_transform.dest_tensors,
                dest_tensors=[output_name],
                operator=Operator(
                    op_type="Identity",
                    attributes={},
                    input_shapes=input_transform.operator.output_shapes,
                    output_shapes=input_transform.operator.output_shapes
                )
            )
            return identity_transform

        max_rank_attach_point = self.max_rank_attach_point_map[attach_point_info.name]

        max_rank_tensor_name = max_rank_attach_point.lora_tensor_names.lora_a_weight_name
        weight_A_transform = add_transform(
            usecase=usecase,
            input_transform=a_transform,
            output_name=max_rank_tensor_name)

        max_rank_tensor_name = max_rank_attach_point.lora_tensor_names.lora_b_weight_name
        weight_B_transform = add_transform(
            usecase=usecase,
            input_transform=b_transform,
            output_name=max_rank_tensor_name)

        return weight_A_transform, weight_B_transform

    def _add_pad_transforms(self, usecase, a_transform, b_transform, attach_point_info):
        def add_transform(usecase, input_transform, attach_point_info, rank_axis):
            def add_pad_constant(pad_value):
                transform_graph = self.transform_manager.get_transform_graph(usecase + self.order_suffix)
                pad_name = "pad_" + "_".join([str(val) for val in pad_value])
                pad_shape = [1, len(pad_value)]
                if pad_name not in transform_graph.produced_tensors:
                    self.transform_manager.add_transform(
                        graph_id=usecase + self.order_suffix,
                        src_tensors=[],
                        dest_tensors=[pad_name],
                        operator=Operator(
                            op_type="Constant",
                            attributes={
                                "value_ints":pad_value
                            },
                            input_shapes=[],
                            output_shapes=[pad_shape]
                        )
                    )
                
                return pad_name, pad_shape

            input_shape = input_transform.operator.output_shapes[0]
            usecase_rank = input_shape[rank_axis]
            max_rank = attach_point_info.max_rank
            output_shape = list(input_shape)
            output_shape[rank_axis] = max_rank

            if usecase_rank == max_rank:
                return input_transform

            pad_amount = max_rank - usecase_rank

            src_name = input_transform.dest_tensors[0]
            dest_name = src_name + "_padded"

            num_axes = len(input_shape)
            pads = [0 for _ in range(num_axes * 2)]
            pads[num_axes + rank_axis] = pad_amount
            pad_name, pad_shape = add_pad_constant(pad_value=pads)

            tensor_dtypes_info = {
                pad_name: 'int32'
            }

            pad_transform = self.transform_manager.add_transform(
                graph_id=usecase + self.order_suffix,
                src_tensors=[src_name, pad_name],
                tensor_dtypes=tensor_dtypes_info,
                dest_tensors=[dest_name],
                operator=Operator(
                    op_type="Pad",
                    input_shapes=[input_shape, pad_shape],
                    output_shapes=[output_shape]
                )
            )

            return pad_transform

        weight_A_pad_transform = add_transform(
            usecase=usecase,
            input_transform=a_transform,
            attach_point_info=attach_point_info,
            rank_axis=next(iter(attach_point_info.weight_info.values())).lora_weightA_rank_axis
        )

        weight_B_pad_transform = add_transform(
            usecase=usecase,
            input_transform=b_transform,
            attach_point_info=attach_point_info,
            rank_axis=next(iter(attach_point_info.weight_info.values())).lora_weightB_rank_axis
        )

        return weight_A_pad_transform, weight_B_pad_transform


    def _add_concat_transforms(self, usecase, weight_A_transforms, weight_B_transforms, attach_point_info):
        def add_transform(usecase, input_transforms, dest_tensors, concat_axis):
            src_tensors = [transform.dest_tensors[0] for transform in input_transforms]

            input_shapes = []
            for transform in input_transforms:
                for output_shape in transform.operator.output_shapes:
                    input_shapes.append(output_shape)

            output_shape = list(input_shapes[0])
            usecase_rank = sum([shape[concat_axis] for shape in input_shapes])
            output_shape[concat_axis] = usecase_rank

            concat_transform = self.transform_manager.add_transform(
                graph_id=usecase + self.order_suffix,
                src_tensors=src_tensors,
                dest_tensors=dest_tensors,
                operator=Operator(
                    op_type="Concat",
                    attributes={"axis": concat_axis},
                    input_shapes=input_shapes,
                    output_shapes=[output_shape]
                )
            )

            return concat_transform


        if len(weight_A_transforms) == 1:
            # single adapter attach point so nothing to concatenate
            return weight_A_transforms[0], weight_B_transforms[0]

        ap_lora_tensor_names = next(iter(attach_point_info.tensor_names.values()))

        dest_tensors = [ap_lora_tensor_names.lora_a_weight_name]
        concat_axis = next(iter(attach_point_info.weight_info.values())).lora_weightA_rank_axis
        weight_A_concat_transform = add_transform(usecase, weight_A_transforms, dest_tensors, concat_axis)

        dest_tensors = [ap_lora_tensor_names.lora_b_weight_name]
        concat_axis = next(iter(attach_point_info.weight_info.values())).lora_weightB_rank_axis
        weight_B_concat_transform = add_transform(usecase, weight_B_transforms, dest_tensors, concat_axis)

        return weight_A_concat_transform, weight_B_concat_transform

    def _get_adapter_transforms(self, usecase, adapters, attach_point_info):
        def add_transform(usecase, input_name, output_name, input_shape):

            return self.transform_manager.add_transform(
                graph_id=usecase + self.order_suffix,
                src_tensors=[input_name],
                dest_tensors=[output_name],
                operator=Operator(
                    op_type="Identity",
                    attributes={},
                    input_shapes=[input_shape],
                    output_shapes=[input_shape]
                )
            )

        weight_A_transforms = []
        weight_B_transforms = []

        for adapter in adapters:
            original_input_name = attach_point_info.tensor_names[adapter].lora_a_weight_name
            input_name = f"{original_input_name}_{adapter}"
            input_shape = attach_point_info.weight_info[adapter].lora_weightA_shape
            output_name = f"{input_name}_id"
            transform = add_transform(usecase, input_name, output_name, input_shape)
            weight_A_transforms.append(transform)

            original_input_name = attach_point_info.tensor_names[adapter].lora_b_weight_name
            input_name = f"{original_input_name}_{adapter}"
            input_shape = attach_point_info.weight_info[adapter].lora_weightB_shape
            output_name = f"{input_name}_id"
            transform = add_transform(usecase, input_name, output_name, input_shape)
            weight_B_transforms.append(transform)

        return weight_A_transforms, weight_B_transforms


class LoraSerializer(object):
    def __init__(
            self,
            concurrency_infos,
            safe_tensor_path,
            indices_map,
            attach_point_info_map,
            max_rank_attach_point_map,
            output_dir,
            max_graph_path,
            quant_updatable_mode,
            transforms_metadata,
            dump_onnx=False
    ):
        self.concurrency_infos = concurrency_infos
        self.safe_tensor_path = safe_tensor_path
        self.indices_map = indices_map
        self.attach_point_info_map = attach_point_info_map
        self.max_rank_attach_point_map = max_rank_attach_point_map
        self.output_dir = output_dir
        self.concurrency_weight_file_path = {}
        self.concurrency_encodings_file_path = {}
        self.max_graph_path = max_graph_path
        self.quant_updatable_mode = quant_updatable_mode
        self.encoding_serializer = EncodingSerializer(
            self.concurrency_infos,
            self.attach_point_info_map,
            self.max_rank_attach_point_map,
            quant_updatable_mode,
            self.output_dir,
        )
        self.dump_onnx = dump_onnx
        self.transforms_metadata = transforms_metadata


    @staticmethod
    def __concatenate_weights(weight_list, axis, max_rank):
        """
        Concatenates a list of n-dimensional array along the specified axis and
        adds padding to the concatenated vector till specified max rank
        :param weight_list: a list of n-d arrays
        :param axis: axis along with array will be concatenated
        :param max_rank: the required rank for the given axis
        :return: A concatenated array
        """
        # concatenate all the weights along the axis
        concatenated_weight = np.concatenate(weight_list, axis=axis)

        # calculate the required padding
        padding_needed = max_rank - concatenated_weight.shape[axis]
        if padding_needed > 0:
            padding_shape = list(concatenated_weight.shape)
            padding_shape[axis] = padding_needed
            padding = np.full(padding_shape, 0, dtype=np.float32)
            # concatenate the padding tensor to the weights
            padded_concatenated_weight = np.concatenate([concatenated_weight, padding], axis=axis)
        else:
            padded_concatenated_weight = concatenated_weight

        return padded_concatenated_weight

    def is_lora_alpha_updateable(self):
        return self.encoding_serializer.is_lora_alpha_updateable

    def generate_safetensors_for_concurrency(self, concurrency_info, adapter_weights):
        """
        Generate concatenated weights for max rank graph for the given concurrency(or use case)
        and save it in the safetensor format.
        Along with lora A and lora B node weights, it also includes the indices tensor required for this concurrency
        :param concurrency_info: ConcurrencyInfo object
        :param adapter_weights: A dict containing all the adapter weights.
        :return: A dict containing all the weights for this concurrency
        """
        concurrency_safetensors = {}
        for attach_point_name in self.attach_point_info_map:
            attach_point_info = self.attach_point_info_map[attach_point_name]
            max_rank_attach_point = self.max_rank_attach_point_map[attach_point_name]
            # Initialize lora A and lora B weight with default values
            lora_a_weight = np.zeros(max_rank_attach_point.lora_a_weight_shape, dtype=np.float32)
            lora_b_weight = np.zeros(max_rank_attach_point.lora_b_weight_shape, dtype=np.float32)
            # update lora A and lora B weight if this attach point exists in this concurrency
            if attach_point_name in concurrency_info.attach_point_names:
                lora_a_weights = []
                lora_b_weights = []
                # Extract all the adapter weights for this attach point required for this concurrency
                for adapter_name in concurrency_info.adapter_names:
                    if adapter_name in attach_point_info.adapter_names:
                        lora_a_name = attach_point_info.weight_info[adapter_name].lora_weightA_name
                        lora_b_name = attach_point_info.weight_info[adapter_name].lora_weightB_name
                        lora_a_weights.append(adapter_weights[lora_a_name])
                        lora_b_weights.append(adapter_weights[lora_b_name])

                # Max rank for this attach point
                max_rank = attach_point_info.max_rank

                # Concatenate all the extracted weights along the required dimension.
                # ------------------------------------------------------------------------------|
                # |   op-type    |   lora A concatenated axis   |    lora B Concatenated axis   |
                # |--------------|--------------------------------------------------------------|
                # |    Conv      |           0                  |              1                |
                # |    MatMul    |           1                  |              0                |
                # -------------------------------------------------------------------------------

                if attach_point_info.op_type == "Conv":
                    lora_a_weight = self.__concatenate_weights(lora_a_weights, 0, max_rank)
                    lora_b_weight = self.__concatenate_weights(lora_b_weights, 1, max_rank)
                elif attach_point_info.op_type == "MatMul":
                    lora_a_weight = self.__concatenate_weights(lora_a_weights, 1, max_rank)
                    lora_b_weight = self.__concatenate_weights(lora_b_weights, 0, max_rank)

            # Extract the new name of Lora A and B node for this attach point in the max graph.
            lora_a_weight_name = max_rank_attach_point.lora_tensor_names.lora_a_weight_name
            lora_b_weight_name = max_rank_attach_point.lora_tensor_names.lora_b_weight_name

            concurrency_safetensors[lora_a_weight_name] = lora_a_weight
            concurrency_safetensors[lora_b_weight_name] = lora_b_weight

            # Get the indices tensor for this attach point
            indices_tensor = self.indices_map[concurrency_info.name].attach_pt_indices[attach_point_name].alpha_indices
            indices_tensor = np.array(indices_tensor)
            indices_tensor_name = max_rank_attach_point.alpha_separation_gather_indices_tensor_name
            concurrency_safetensors[indices_tensor_name] = indices_tensor

        return concurrency_safetensors

    def generate_and_save_safetensors(self):
        """
        Function to generate safe tensor for each concurrency.
        return: None
        """
        adapter_weights = load_file(self.safe_tensor_path)
        for concurrency_info in self.concurrency_infos:
            if concurrency_info.is_base():
                continue
            concurrency_safetensors = self.generate_safetensors_for_concurrency(concurrency_info, adapter_weights)
            # save the weights in the safe tensor file
            path = os.path.join(self.output_dir, "{}.safetensors".format(concurrency_info.name))
            save_file(concurrency_safetensors, path)
            self.concurrency_weight_file_path[concurrency_info.name] = path
            log_info("Safetensors file for {} concurrency saved at {}".format(concurrency_info.name, path))

    def dump_patched_onnx_model(self):
        """
        Dump the patched Onnx file for all the concurrences.
        :return: None
        """
        for concurrency_info in self.concurrency_infos:
            if concurrency_info.is_base():
                continue
            # Load the ONNX model
            model = onnx.load(self.max_graph_path, load_external_data=True)
            concurrency_name = concurrency_info.name
            # load the safetensors file for this concurrency
            safetensor_file_path = self.concurrency_weight_file_path[concurrency_name]
            safetensors_dict = load_file(safetensor_file_path)

            # Apply the safetensors file and generate the patched Onnx model
            patched_model = apply_safetensors_to_onnx(model, safetensors_dict)

            # Save the patched Onnx model
            path = os.path.join(self.output_dir, "{}.onnx".format(concurrency_name))
            onnx.save(patched_model, path, save_as_external_data=True,
                      all_tensors_to_one_file=True, location=concurrency_name+".data")
            log_info("Patched ONNX model for use-case {} saved at {}".format(concurrency_name, path))

    def generate_and_save_importer_config(self):
        """
        Generate lora config for qairt-lora-importer tool. It will contain the information about each use case.
        :return: None
        """
        importer_config_data = {"use_case": []}
        for concurrency_name in self.concurrency_weight_file_path:
            use_case_dict = dict()
            use_case_dict['model_name'] = self.max_graph_path
            use_case_dict['name'] = concurrency_name
            use_case_dict['lora_weights'] = self.concurrency_weight_file_path[concurrency_name]
            if concurrency_name in self.concurrency_encodings_file_path:
                use_case_dict['quant_overrides'] = self.concurrency_encodings_file_path[concurrency_name]
            importer_config_data["use_case"].append(use_case_dict)

        save_path = os.path.join(self.output_dir, "lora_importer_config.yaml")
        log_info("Importer Config saved at {}".format(save_path))

        with open(save_path, "w") as f:
            yaml.dump(importer_config_data, f)

    def serialize(self):
        """
        Generate the following output files of the qairt creator tool.
          - Safetensors file and encodings file per concurrency
          - Encodings file and encodings file per concurrency
          - A txt file containing lora tensor names
          - Lora Importer YAML config file
        :return: None
        """
        # generate concatenated weight per concurrency and save in safetensor file
        log_debug("Generating safetensors file and encoding file for each concurrency...")
        self.generate_and_save_safetensors()

        if self.dump_onnx:
            # Dump the patched ONNX model
            self.dump_patched_onnx_model()

        # Generate encodings per concurrency and dump the encodings in a json file.
        # This steps also generates encoding for the base model.
        self.encoding_serializer.serialize()
        self.concurrency_encodings_file_path = self.encoding_serializer.concurrency_encodings_file_path
        log_debug("Successfully generated safetensors file and encoding file for each concurrency.")

        # Generate and save all the updateable tensor in the max rank graph
        log_debug("Generating lora tensor names list...")
        tensor_names_serializer = TensorNamesSerializer(self.max_rank_attach_point_map, self.quant_updatable_mode)
        tensor_names_serializer.save_tensor_names(path=os.path.join(self.output_dir, "lora_tensor_names.txt"))
        log_debug("Successfully generated lora tensor names list.")

        # Create Lora importer yaml config
        log_debug("Generating yaml config for lora importer tool...")
        self.generate_and_save_importer_config()
        log_debug("Successfully generated yaml config for lora importer tool.")

        # Generate transform metadata
        if self.transforms_metadata:

            log_debug("Generating lora creator metadata...")
            transform_metadata_serializer = TransformMetadataSerializer(
                self.concurrency_infos,
                self.attach_point_info_map,
                self.max_rank_attach_point_map,
                self.indices_map,
                self.transforms_metadata
            )
            transform_metadata_serializer.save_metadata(output_path=os.path.join(self.output_dir, "transforms_metadata.json"))
            log_debug("Successfully saved transform metadata.")
