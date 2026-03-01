# ==============================================================================
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# All Rights Reserved.
# Confidential and Proprietary - Qualcomm Technologies, Inc.
#
# ==============================================================================

"""
ModelTransformerConfig class.
"""

from dataclasses import dataclass, field
from enum import Enum
from types import NoneType
from typing import Any, List, Optional, Type


class QuantizationStage(Enum):
    """
    Represents the quantization stage for running the transformations.

    Attributes:
        PRE_QUANT (str): Indicates the stage before quantization.
        POST_QUANT (str): Indicates the stage after quantization.
    """

    PRE_QUANT = "PRE_QUANT"
    POST_QUANT = "POST_QUANT"


@dataclass
class SplitModelConfig:
    """
    Configuration for splitting a model into multiple subgraphs.
    """

    num_splits: int = 1
    """
    Number of splits we want to divide the model up into.
    """
    split_embedding: bool = False
    """
    Split embedding into its own subgraph/model.
    """
    split_lm_head: bool = False
    """
    Split LM head into its own subgraph/model.
    """
    skip_verification: bool = False
    """
    Skip ONNXRT verification of comparing full model outputs to splits outputs
    """
    log_level: str = "info"
    """
    Level/Severity of events to log.
    """


@dataclass
class M2sStartPoint:
    """
    Configuration for custom starting points used in MHA2SHA transformation

    This dataclass defines where the MHA2SHA transformation should begin for attention patterns
    that don't follow the standard QKV MatMul pattern

    Example:
        For a model with past_key/past_value tensors that need custom MHA2SHA conversion:

        start_point = M2sStartPoint(
            name_pattern="past_(key|value)_(\d+)_out",
            split_axis=1,  # Head axis for 4D tensors
            split_map={32: 8, -1: 1}  # Optiona. 32 heads -> 8 heads, others -> 1 head
        )
    """

    name_pattern: str
    """
    Regular expression pattern to match tensor names where MHA2SHA conversion should start

    The pattern identifies tensors that require GroupSlice insertion after their producer nodes
    to enable multi-head to single-head attention conversion. This handles non-standard attention
    patterns or special cases like past_key/past_value tensors in models like Samsung Gauss3

    Example pattern:
        - "past_(key|value)_(\d+)_out" - Matches past key/value output tensors
    """

    split_axis: int
    """
    The head axis along which to split the multi-head attention into single heads

    This specifies which dimension contains the head information that should be split during
    the MHA2SHA conversion. Common values:
        - 0: Head axis for 3D tensors [heads, seq_len, head_dim]
        - 1: Head axis for 4D tensors [batch, heads, seq_len, head_dim]

    The choice depends on the tensor's shape and the model's attention architecture
    """

    split_map: Optional[dict[int, int]] = None
    """
    Optional mapping from input head count to output head count for the MHA2SHA conversion

    Defines how many heads the multi-head attention should be converted into based on its
    current head count. If not provided, defaults to {-1: 1} (convert any multi-head
    attention into single-head attention).

    Format: {input_head_count: output_head_count}
    Special key -1 acts as a wildcard for any head count not explicitly specified.

    Examples:
        - {32: 8, 16: 4, -1: 1}: 32->8 heads, 16->4 heads, others->1 head
        - {-1: 1}: Convert any multi-head attention to single-head (default behavior)
        - {128: 8}: Only convert 128-head attention to 8 heads, leave others unchanged
    """


@dataclass
class ARn_ContextLengthConfig:
    context_length: int = 4096
    auto_regression_number: List[int] = field(default_factory=lambda: [128])


@dataclass
class MhaConfig:
    """
    Collection of configuration options used (exclusively) for the alternate (version 2) MHA to SHA conversion algorithm.
    If this configuration is not present, the legacy (v1) algorithm will be used.
    """

    extract_lorav2_alpha: bool = False
    permute_kv_cache_io: bool = False
    key_cache_name_pattern: str = "past_key_(\d)+_in|past_key_(\d)+_out"
    value_cache_name_pattern: str = "past_value_(\d)+_in|past_value_(\d)+_out"
    m2s_head_split_map: dict[int, int] | None = None
    m2s_additional_start_points: list[M2sStartPoint] | None = None
    enable_validation: bool = False
    validation_kwargs: dict | None = None  # Optional dictionary of arguments for validation.
    #    It can contain:
    #      - input_raw_list_path: str - Path to a file listing input files.
    #      - input_raw_base_dir: str - Base directory for input files.


@dataclass
class ModelTransformerConfig:
    """
    Parent configuration for all transformation settings.

    Attributes:
        arn_cl_options (ARN_CL_Options): Configuration for ARN (Auto Regression) and Context Length (CL)
        split_model (SplitModel): Configuration for splitting a model into multiple subgraphs.
    """

    arn_cl_options: ARn_ContextLengthConfig = field(default_factory=ARn_ContextLengthConfig)
    split_model: SplitModelConfig = field(default_factory=SplitModelConfig)
    mha_config: Optional[MhaConfig] = None

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    @classmethod
    def from_dict(cls, config_dict: dict[str, Any]) -> "ModelTransformerConfig":
        # Mapping of transformation names to their corresponding configuration classes
        transformation_config_classes: dict[str, Type] = {
            "arn_cl_options": ARn_ContextLengthConfig,
            "split_model": SplitModelConfig,
            "mha_config": MhaConfig,
        }

        # Initialize TransformConfig dynamically
        transform_config_kwargs = {}
        for key, config_class in transformation_config_classes.items():
            if key in config_dict:
                item_value = config_dict[key]  # Get the value once

                # Check if item_value is already an instance of the expected class
                if isinstance(item_value, config_class):
                    # It's already the correct type, just assign it directly
                    transform_config_kwargs[key] = item_value
                elif isinstance(item_value, dict):
                    # It's a dictionary, so instantiate the class with it
                    transform_config_kwargs[key] = config_class(**item_value)
                elif isinstance(item_value, NoneType):
                    transform_config_kwargs[key] = None
                else:
                    # Handle unexpected types if necessary, e.g., raise an error or log
                    raise TypeError(
                        f"Expected '{key}' to be a dictionary or an instance of "
                        f"'{config_class.__name__}', but got '{type(item_value).__name__}'."
                    )
        return cls(**transform_config_kwargs)
