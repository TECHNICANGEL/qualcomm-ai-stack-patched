# =============================================================================
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# All rights reserved.
# Confidential and Proprietary - Qualcomm Technologies, Inc.
#
# =============================================================================
import argparse
import json
import os

from qti.aisw.accuracy_debugger.argparser.framework_runner_parser import FrameworkRunnerParser
from qti.aisw.accuracy_debugger.argparser.inference_engine_parser import InferenceEngineParser
from qti.aisw.accuracy_debugger.common_config import InputSample, NetRunnerInputArguments
from qti.aisw.accuracy_debugger.model_snooper.config import (
    validate_quantization_params,
)
from qti.aisw.accuracy_debugger.utils.constants import (
    Algorithm,
    supported_backends,
    supported_platforms,
)
from qti.aisw.tools.core.modules.api.definitions.common import BackendType
from qti.aisw.tools.core.modules.context_bin_gen.context_bin_gen_module import GenerateConfig
from qti.aisw.tools.core.utilities.comparators.common import COMPARATORS
from qti.aisw.tools.core.utilities.comparators.factory import get_comparator


class ModelSnooperParser(FrameworkRunnerParser, InferenceEngineParser):
    """This is a parser for Snooper tool"""

    def __init__(self, component="snooping"):
        super().__init__(component)

    def _initialize(self):
        """Create parser with snooper tool specific arguments"""
        # Add config file option before other arguments
        self.optional.add_argument(
            "--config",
            type=str,
            required=False,
            help="Specifies the path to a JSON configuration file that defines debugger CLI options."
            "When this option is used, no other CLI arguments should be proivded. "
            "The configuration file is required to compare two QNN backends using the oneshot algorithm.\n"
            "Note: Currently, the configuration file supports only options related to "
            "comparing two QNN backends that start from readily executable DLC files.",
        )
        self.optional.add_argument(
            "--algorithm",
            type=Algorithm,
            required=False,
            choices=[algo.value for algo in Algorithm],
            default=Algorithm.ONESHOT,
            help="Algorithm to use to debug the model.",
        )
        super()._initialize()
        self.required.add_argument(
            "--backend",
            type=str.upper,
            required=True,
            choices=[backend.value for backend in supported_backends],
            help="Backend type for inference to be run",
        )
        self.required.add_argument(
            "--platform",
            type=str,
            required=True,
            choices=[platform.value for platform in supported_platforms],
            help="The type of device platform to be used for inference",
        )
        self.optional.add_argument("--input_list", help=argparse.SUPPRESS)
        self.optional.add_argument(
            "--golden_reference",
            required=False,
            help="The path of directory where golden reference tensor files are saved.",
        )
        self.optional.add_argument(
            "--is_qnn_golden_reference",
            action="store_true",
            required=False,
            default=False,
            help="""Specifies that outputs passed with --golden_reference are dumped by QNN.
            This option should be used only when --golden_reference is supplied.""",
        )
        self.optional.add_argument(
            "--retain_compilation_artifacts",
            action="store_true",
            required=False,
            default=False,
            help="Flag to retain compilation artifacts.",
        )
        self.optional.add_argument(
            "--comparator",
            type=COMPARATORS,
            nargs="+",
            required=False,
            choices=[comp.value for comp in COMPARATORS],
            default=[COMPARATORS.MSE],
            help="Comparator to use to compare tensors. For multiple comparators, "
            "specify as follows: --comparator mse std",
        )
        self.optional.add_argument(
            "--offline_prepare",
            action="store_true",
            required=False,
            default=None,
            help=" Boolean to indicate offline preapre of the graph",
        )
        self.optional.add_argument(
            "--debug_subgraph_inputs",
            type=str,
            default=None,
            required=False,
            help="pass a comma separated inputs for the subgraph which is to be debugged."
            "Currently support is limited to layerwise and cumulative algorithms.",
        )
        self.optional.add_argument(
            "--debug_subgraph_outputs",
            type=str,
            default=None,
            required=False,
            help="pass a comma separated outputs for the subgraph which is to be debugged."
            "Currently support is limited to layerwise and cumulative algorithms.",
        )
        self.optional.add_argument(
            "--compulsory_overrides",
            type=str,
            required=False,
            default=None,
            help="""The path to json file containing a compulsory override of the encodings passed.
            This is to be used with Layerwise and Cumulative Layerwise algorithm only. Maintain
            the structure of encodings as per the supplied encodings or the encodings generated by
            QNN""",
        )

        # Supress arguments related to custom ops. Enabled them when custom op supported enabled in
        # snooping algorithms.
        self.optional.add_argument("--op_package_config", default=[], help=argparse.SUPPRESS)
        self.optional.add_argument("--converter_op_package_lib", default=[], help=argparse.SUPPRESS)
        self.optional.add_argument("--package_name", default="", type=str, help=argparse.SUPPRESS)
        self.optional.add_argument("--op_package_lib", default=[], help=argparse.SUPPRESS)
        self.optional.add_argument("--op_packages", default=[], help=argparse.SUPPRESS)

    def _get_context_bin_args(self, args: argparse.Namespace) -> argparse.Namespace:
        """Validate and build context bin arguments from the parsed arguments.

        Args:
            args (argparse.Namespace): The parsed arguments.

        Returns:
            GenerateConfig: The context bin arguments.
        """
        # In case of offline_prepare, create context_bin_args to pass to context_bin_gen
        if args.offline_prepare:
            context_bin_args = GenerateConfig(
                profiling_level=args.profiling_level,
                op_packages=args.op_packages,
            )
            return context_bin_args
        else:
            return None

    def _get_net_run_args(self, args: argparse.Namespace) -> argparse.Namespace:
        """Validate and build net run arguments from the parsed arguments.

        Args:
            args (argparse.Namespace): The parsed arguments.

        Returns:
            NetRunnerInputArguments: The net run arguments.
        """
        net_run_args = NetRunnerInputArguments(
            perf_profile=args.perf_profile,
            profiling_level=args.profiling_level,
            op_packages=args.op_packages,
        )
        return net_run_args

    def parse(self, args: list) -> argparse.Namespace:
        """Parse the arguments.

        Args:
            args (list): Arguments from the user to be parsed
        Returns:
            argparse.Namespace | dict: parsed arguments
        """
        # First, create a temporary parser just to check if --config is present
        temp_parser = argparse.ArgumentParser(add_help=False)
        temp_parser.add_argument("--config", type=str)
        temp_args, _ = temp_parser.parse_known_args(args)

        if temp_args.config:
            # Config file is provided
            config_file = temp_args.config

            # Ensure no other arguments are provided except --config
            if len(args) > 2:  # More than just --config and its value
                raise argparse.ArgumentError(
                    None,
                    "When --config is provided, no other command line arguments should be specified.",
                )

            if not os.path.exists(config_file):
                raise argparse.ArgumentError(None, f"Config file '{config_file}' does not exist.")

            # Parse the config file
            with open(config_file, "r") as f:
                try:
                    config = json.load(f)
                except json.JSONDecodeError as e:
                    raise argparse.ArgumentError(None, f"Invalid JSON in config file: {str(e)}")

            return self._parse_json_config(config)

        else:
            # Normal parsing without config file
            self._initialize()
            parsed_args = self._parser.parse_args(args)
            return self._verify_and_update_parsed_args(parsed_args)

    def _parse_json_config(self, config: dict) -> dict:
        """Parse and validate a JSON configuration file.

        This method processes a configuration dictionary loaded from a JSON file,
        validates required fields, and converts the configuration into the format
        expected by the model snooper input config.

        Args:
            config (dict): Dictionary containing configuration parameters loaded from a JSON file

        Returns:
            dict: Processed configuration dictionary with validated parameters

        Raises:
            argparse.ArgumentError: If required fields are missing or invalid in the config
        """
        parsed_dict = {}
        # Process the reference config JSON structure
        if "reference_config" not in config:
            raise argparse.ArgumentError(
                None, "Missing required field 'reference_config' in config file"
            )

        ref_config = config["reference_config"]

        # Check for required fields in reference_config
        required_ref_fields = ["dlc_file", "backend", "platform"]
        for field in required_ref_fields:
            if field not in ref_config:
                raise argparse.ArgumentError(
                    None, f"Missing required field '{field}' in reference_config"
                )
        parsed_dict["reference_config"] = {}
        parsed_dict["reference_config"]["dlc_file"] = ref_config["dlc_file"]
        parsed_dict["reference_config"]["platform"] = ref_config["platform"]
        parsed_dict["reference_config"]["backend"] = ref_config["backend"].upper()
        if "netrun_backend_extension_config" in ref_config:
            parsed_dict["reference_config"]["netrun_backend_extension_config"] = ref_config[
                "netrun_backend_extension_config"
            ]

        # Process the target config JSON structure
        if "target_config" not in config:
            raise argparse.ArgumentError(
                None, "Missing required field 'target_config' in config file"
            )

        target_config = config["target_config"]
        # Check for required fields in reference_config
        required_ref_fields = ["dlc_file", "backend", "platform"]
        for field in required_ref_fields:
            if field not in target_config:
                raise argparse.ArgumentError(
                    None, f"Missing required field '{field}' in target_config"
                )
        parsed_dict["target_config"] = {}
        parsed_dict["target_config"]["dlc_file"] = target_config["dlc_file"]
        parsed_dict["target_config"]["platform"] = target_config["platform"]
        parsed_dict["target_config"]["backend"] = target_config["backend"].upper()
        if "netrun_backend_extension_config" in target_config:
            parsed_dict["target_config"]["netrun_backend_extension_config"] = target_config[
                "netrun_backend_extension_config"
            ]

        # Handle required top-level field
        if "input_sample" in config:
            parsed_dict["input_sample"] = self._get_input_sample(config["input_sample"])
        else:
            raise argparse.ArgumentError(
                None, "Missing required field 'input_sample' in config file"
            )

        # Handle optional top-level fields
        parsed_dict["comparators"] = (
            [get_comparator(comp) for comp in config["comparators"]]
            if "comparators" in config
            else [get_comparator(COMPARATORS.MSE)]
        )

        parsed_dict["working_directory"] = (
            config["working_directory"] if "working_directory" in config else None
        )

        parsed_dict["log_level"] = config["log_level"] if "log_level" in config else "info"
        return argparse.Namespace(**parsed_dict)

    def _get_input_sample(self, input_sample: list) -> list[InputSample]:
        """Parse input sample configuration from JSON into InputSample objects.

        Args:
            input_sample (list): List of dictionaries containing input sample configurations
                                with keys like 'name', 'raw_file', 'dimensions', and optionally 'data_type'

        Returns:
            list[InputSample]: List of InputSample objects created from the input configurations
        """
        input_sample_objs = []

        for item in input_sample:
            input_sample_objs.append(
                InputSample(
                    name=item["name"],
                    raw_file=item["raw_file"],
                    dimensions=item["dimensions"],
                    data_type=item["data_type"] if "data_type" in item else "float32",
                )
            )
        return input_sample_objs

    def _verify_and_update_parsed_args(self, args: argparse.Namespace) -> argparse.Namespace:
        """Validates and updates parsed args
        Args:
            args (argparse.Namespace): parsed arguments
        Returns:
            argparse.Namespace: Verified and updated arguments
            - Sets offline_prepare=True if backend supports it
            - Sets float_fallback=True if quantization_overrides provided without calibration_input_list
        """
        backend = BackendType(args.backend)
        # Enable offline prepare if backend supports.
        if args.offline_prepare is None and backend in BackendType.offline_preparable_backends():
            args.offline_prepare = True

        # Either quantization_overrides or calibration_input_list should be provided
        validate_quantization_params(
            args.calibration_input_list, args.quantization_overrides, args.algorithm, backend
        )

        # If user has provided quantization_overrides and no calibration data then
        # make float_fallback True
        if args.quantization_overrides and not args.calibration_input_list:
            args.float_fallback = True

        args = super()._verify_and_update_parsed_args(args)

        # Update comparator by getting the relevant comparator class
        args.comparator = [get_comparator(comp) for comp in args.comparator]

        if args.is_qnn_golden_reference and args.golden_reference is None:
            raise Exception(
                "--is_qnn_golden_reference is allowed only when --golden_reference is supplied."
            )

        # Parse debug_subgraph_input and outputs
        if args.debug_subgraph_inputs:
            args.debug_subgraph_inputs = args.debug_subgraph_inputs.split(",")
        if args.debug_subgraph_outputs:
            args.debug_subgraph_outputs = args.debug_subgraph_outputs.split(",")
        return args
