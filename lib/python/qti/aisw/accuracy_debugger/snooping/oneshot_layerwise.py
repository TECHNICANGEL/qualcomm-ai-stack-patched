# =============================================================================
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# All rights reserved.
# Confidential and Proprietary - Qualcomm Technologies, Inc.
#
# =============================================================================
import json
import logging
from pathlib import Path

import numpy as np
import onnx  # noqa
import pandas as pd
from numpy.typing import NDArray
from qti.aisw.accuracy_debugger.common_config import (
    ConverterInputArguments,
    NetRunnerInputArguments,
)
from qti.aisw.accuracy_debugger.framework_runner.frameworks.onnx_framework import (
    CustomOnnxFramework,
)
from qti.aisw.accuracy_debugger.model_snooper.config import BackendConfig, ModelSnooperInputConfig
from qti.aisw.accuracy_debugger.snooping.snooper import Snooper
from qti.aisw.accuracy_debugger.snooping.snooper_utils import ActivationInfo, filter_snooping_report
from qti.aisw.accuracy_debugger.utils.constants import CSV_TO_JSON_FIELDS_MAP, Algorithm
from qti.aisw.accuracy_debugger.utils.exceptions import VerificationError
from qti.aisw.accuracy_debugger.utils.file_utils import dump_json
from qti.aisw.accuracy_debugger.utils.helper import create_working_directory_with_timestamp
from qti.aisw.tools.core.modules.api.definitions.common import BackendType
from qti.aisw.tools.core.modules.context_bin_gen.context_bin_gen_module import GenerateConfig
from qti.aisw.tools.core.utilities.comparators.comparator import Comparator
from qti.aisw.tools.core.utilities.framework.utils.helper import Helper
from qti.aisw.tools.core.utilities.tensor_mapping.tensor_mapping import (
    TensorMapper,
    TensorMapperInputConfig,
)


class OneshotLayerwiseSnooper(Snooper):
    """Subclass for oneshot layerwise algorithm."""

    def __init__(self, logger: logging.Logger):
        """Initializes the OneshotLayerwiseSnooper.

        Args:
            logger (logging.Logger): A python logger instance
        """
        # Initialize the parent Snooper class with the oneshot algorithm name and logger
        super().__init__(name=Algorithm.ONESHOT, logger=logger)
        # Initialize inference_output_config to None, will be set during execution
        self.inference_output_config = None

    def run(self, modelsnooper_input_config: ModelSnooperInputConfig) -> tuple[Path, Path]:
        """This is entry point method of oneshot algorithm. It accepts data necessary to debug the
        model via modelsnooper input config and generates report.

        Args:
            modelsnooper_input_config: Model Snooper input configuration.

        Returns:
           tuple: File paths to csv and json snooping report.
        """
        # Call parent's run method to perform initial setup
        super().run(modelsnooper_input_config=modelsnooper_input_config)

        # Extract configuration parameters from the input config
        comparators = modelsnooper_input_config.comparators
        dump_output_tensors = modelsnooper_input_config.dump_output_tensors
        golden_reference_path = modelsnooper_input_config.golden_reference_path
        input_tensors = modelsnooper_input_config.input_sample
        is_qnn_golden_reference = modelsnooper_input_config.is_qnn_golden_reference
        reference_backend_config = modelsnooper_input_config.reference_config
        retain_compilation_artifacts = modelsnooper_input_config.retain_compilation_artifacts
        target_backend_config = modelsnooper_input_config.target_config
        # Create a working directory if not provided
        working_directory = (
            modelsnooper_input_config.working_directory
            or create_working_directory_with_timestamp(sub_directory=self._name + "_snooping")
        )

        # Load input tensors from the provided input sample
        input_sample = self._load_input_tensors(input_tensors)
        # Get reference outputs from either golden reference, reference backend, or framework
        reference_outputs = self._get_reference_outputs(
            reference_backend_config,
            input_sample,
            dump_output_tensors,
            golden_reference_path,
            is_qnn_golden_reference,
            working_directory,
        )
        self._logger.info("Completed reference output generation.")

        # Modify input tensors to handle datatypes not supported by the given backend
        # If all the datatypes are supported, the input remains unchanged
        input_sample, target_backend_config.quantizer_arguments = self._resolve_unsupported_dtypes(
            input_tensors,
            input_sample,
            target_backend_config.quantizer_arguments,
            working_directory,
        )

        # Set up inference output directory
        inference_output_directory = working_directory / "inference_engine"
        inference_output_directory.mkdir(exist_ok=True)

        # Get target outputs by running inference on the target backend
        inference_outputs, dlc_file = self._get_target_outputs(
            target_backend_config, input_sample, dump_output_tensors, inference_output_directory
        )

        # Set up graph info for tensor mapping if using golden reference or reference backend
        if (golden_reference_path and is_qnn_golden_reference) or reference_backend_config:
            graph_info = {"tensor_mapping": {name: name for name in reference_outputs.keys()}}
        else:
            graph_info = None
        # Compare framework outputs with inference output and generate snooping report
        verifier_output = self._verify(
            reference_outputs,
            inference_outputs,
            dlc_file,
            comparators,
            graph_info=graph_info,
            is_qnn_golden_reference=is_qnn_golden_reference,
        )

        # Raise error if verification failed
        if not verifier_output:
            raise VerificationError(
                "Verification of tensors failed. Please check the logs for more details."
            )

        # Get tensor mapping between reference and target tensors
        tensor_mapping_dict = self._get_tensor_mapping(
            reference_backend_config, inference_outputs, reference_outputs, dlc_file
        )

        # Get profile information for both framework and target activations
        framework_activation_info, target_activation_info, _ = self._get_profile_info(
            reference_outputs, dlc_file
        )

        # Set target min, max, median values in target_activation_info
        for inference_tensor, tensor_data in inference_outputs.items():
            if inference_tensor in target_activation_info:
                target_activation_info[inference_tensor].distribution = (
                    np.min(tensor_data),
                    np.max(tensor_data),
                    np.median(tensor_data),
                )
        # Generate the snooping report with all collected data
        csv_snooping_report_path, json_snooping_report_path = self._generate_snooping_report(
            verifier_output,
            comparators,
            working_directory,
            inference_outputs,
            framework_activation_info,
            target_activation_info,
            tensor_mapping_dict,
        )

        # Plot graphs based on the snooping report data
        self._plot_graphs(
            csv_path=csv_snooping_report_path,
            layer_names_column="Source Name",
            comparator_columns=[comparator.name for comparator in comparators],
            output_dir=working_directory,
        )

        # Clean up artifacts if not needed
        if not retain_compilation_artifacts and self.inference_output_config:
            self._logger.info(
                f"Cleaning up compilation artifacts:\n"
                f"Converter DLC: {self.inference_output_config.converter_dlc}\n"
                f"Quantizer DLC: {self.inference_output_config.quantizer_dlc}\n"
                f"Offline Graph: {self.inference_output_config.offline_graph}"
            )
            self.inference_output_config.cleanup_artifacts()

        # Return the path to the generated snooping report
        return csv_snooping_report_path, json_snooping_report_path

    def _get_reference_outputs(
        self,
        reference_backend_config: BackendConfig,
        input_sample: dict[str, NDArray],
        dump_output_tensors: bool,
        golden_reference_path: Path,
        is_qnn_golden_reference: bool,
        working_directory: Path,
    ) -> tuple:
        """Get reference outputs from either golden reference path, reference backend, or framework.

        Args:
            reference_backend_config: Configuration for reference backend.
            input_sample: Input tensors for model execution.
            dump_output_tensors: Flag to enable dumping of output tensors.
            golden_reference_path: Path to pre-generated golden reference data.
            is_qnn_golden_reference: Flag indicating if golden reference is from QNN.
            working_directory: Directory to store intermediate files.

        Returns:
            dict: Dictionary containing reference output tensors.
        """
        # If golden reference path is provided, load data from there
        if golden_reference_path:
            # Load raw files into memory using ONNX framework
            custom_onnx_obj = CustomOnnxFramework(self._logger)
            intermediate_outputs_info = custom_onnx_obj.get_intermediate_outputs_info(self.model)
            reference_outputs = self._load_data_from_directory(
                golden_reference_path, intermediate_outputs_info
            )

            # When golden_reference_path is provided and is_qnn_golden_reference is True, it indicates
            # that given goldens are from QNN and their file names are already sanitized.
            if is_qnn_golden_reference or reference_backend_config:
                self.graph_info = {
                    "tensor_mapping": {name: name for name in reference_outputs.keys()}
                }

        elif reference_backend_config:
            # Generate reference data using inference engine
            reference_output_directory = working_directory / "reference_outputs"
            reference_output_directory.mkdir(exist_ok=True)
            reference_net_run_arguments = reference_backend_config.net_run_arguments

            if not reference_net_run_arguments:
                reference_net_run_arguments = NetRunnerInputArguments(debug=True)
            else:
                reference_net_run_arguments.debug = True

            inference_output_config = self._execute_inference(
                model=reference_backend_config.dlc_file,
                net_runner_args=reference_net_run_arguments,
                net_run_backend_extension=reference_backend_config.net_run_backend_extension,
                input_sample=input_sample,
                backend=reference_backend_config.backend,
                platform=reference_backend_config.platform,
                remote_host_details=reference_backend_config.remote_host_details,
                working_directory=reference_output_directory,
                soc_model=reference_backend_config.soc_model,
                dump_output_tensors=dump_output_tensors,
            )
            reference_outputs = inference_output_config.output_data[0]
        else:
            # Generate reference outputs using framework manager
            reference_outputs = self._generate_reference_data_with_framework(
                self.model, input_sample, dump_output_tensors, working_directory
            )

        return reference_outputs

    def _get_target_outputs(
        self,
        target_backend_config: BackendConfig,
        input_sample: dict[str, NDArray],
        dump_output_tensors: bool,
        inference_output_directory: Path,
    ) -> tuple:
        """Get inference outputs from target backend and return the DLC file.

        This method executes inference using either a pre-compiled DLC file or by compiling
        the model on-the-fly, depending on the provided configuration. It handles both offline
        preparation and direct execution scenarios.

        Args:
            target_backend_config: Configuration for the target backend.
            input_sample: Input tensors for model execution.
            dump_output_tensors: Flag to enable dumping of output tensors.
            inference_output_directory: Directory to store inference outputs.

        Returns:
            tuple: A tuple containing:
                - dict: Dictionary of inference output tensors
                - Path: Path to the DLC file used for inference
        """
        target_net_run_args = target_backend_config.net_run_arguments

        if target_backend_config.dlc_file:
            # If a pre-compiled DLC file is provided, use it directly
            # Set debug flag to true to enable tensor dumping
            if not target_net_run_args:
                target_net_run_args = NetRunnerInputArguments(debug=True)
            else:
                target_net_run_args.debug = True
            # Execute inference using the provided DLC file
            inference_output_config = self._execute_inference(
                model=target_backend_config.dlc_file,
                input_sample=input_sample,
                net_runner_args=target_net_run_args,
                net_run_backend_extension=target_backend_config.net_run_backend_extension,
                backend=target_backend_config.backend,
                platform=target_backend_config.platform,
                remote_host_details=target_backend_config.remote_host_details,
                working_directory=inference_output_directory,
                soc_model=target_backend_config.soc_model,
                dump_output_tensors=dump_output_tensors,
            )
            # Extract inference outputs from the execution results
            inference_outputs = inference_output_config.output_data[0]
            dlc_file = target_backend_config.dlc_file
        else:
            # If no DLC file is provided, we need to compile the model source model
            # Enable framework traces in converter arguments.
            if target_backend_config.converter_arguments:
                target_backend_config.converter_arguments.enable_framework_trace = True
            else:
                target_backend_config.converter_arguments = ConverterInputArguments(
                    enable_framework_trace=True
                )
            target_context_bin_args = target_backend_config.context_bin_gen_arguments
            target_converter_args = target_backend_config.converter_arguments

            # Check if the backend supports offline preparation
            is_offline_preparable = (
                target_backend_config.offline_prepare
                and target_backend_config.backend in BackendType.offline_preparable_backends()
            )

            if not is_offline_preparable:
                # If offiline prepare enabled, enable dug option to dump intermediate outputs.
                if not target_net_run_args:
                    target_net_run_args = NetRunnerInputArguments(debug=True)
                else:
                    target_net_run_args.debug = True
            else:
                # For offline preparable backends, configure context bin generation
                if not target_context_bin_args:
                    target_context_bin_args = GenerateConfig(enable_intermediate_outputs=True)
                else:
                    target_context_bin_args.enable_intermediate_outputs = True

                # Ensure framework traces are enabled in converter arguments
                if not target_converter_args:
                    target_converter_args = ConverterInputArguments(enable_framework_trace=True)
                else:
                    target_converter_args.enable_framework_trace = True

            inference_output_config = self._execute_inference(
                model=self.model,
                converter_args=target_converter_args,
                quantizer_args=target_backend_config.quantizer_arguments,
                context_bin_args=target_context_bin_args,
                context_bin_backend_extension=target_backend_config.context_bin_backend_extension,
                offline_prepare=target_backend_config.offline_prepare,
                net_runner_args=target_net_run_args,
                net_run_backend_extension=target_backend_config.net_run_backend_extension,
                input_sample=input_sample,
                backend=target_backend_config.backend,
                platform=target_backend_config.platform,
                remote_host_details=target_backend_config.remote_host_details,
                working_directory=inference_output_directory,
                soc_model=target_backend_config.soc_model,
                dump_output_tensors=dump_output_tensors,
            )

            # Extract inference outputs and DLC file path from execution results
            inference_outputs = inference_output_config.output_data[0]
            dlc_file = inference_output_config.converter_dlc

        # Store the inference output config for potential cleanup later
        self.inference_output_config = inference_output_config
        return inference_outputs, dlc_file

    def _get_tensor_mapping(
        self, reference_backend_config, target_backend_outputs, reference_outputs, dlc_file
    ) -> dict:
        """Get tensor mapping from source to target."""
        if reference_backend_config:
            # Use direct mapping for reference backend config

            return {key: key for key in target_backend_outputs if key in reference_outputs}
        else:
            # Get tensor mapping from source name to target dlc name
            tensor_mapper_input_config = TensorMapperInputConfig(
                dlc_path=dlc_file, transform_dlc_node_name=False
            )
            tensor_mapping_dict = TensorMapper.run_tensor_mapping_on_dlc(tensor_mapper_input_config)
            # Swap key-value as the mapping is from target dlc-> source tensor

            return {value: key for key, value in tensor_mapping_dict.items()}

    def _generate_snooping_report(
        self,
        verifier_output: dict[tuple[str, str], dict],
        comparators: list[Comparator],
        working_directory: Path,
        inference_data: dict[str, NDArray],
        framework_activation_info: dict[str, ActivationInfo],
        target_activation_info: dict[str, ActivationInfo],
        tensor_mapping: dict,
    ) -> tuple[Path, Path]:
        """Generate a CSV snooping report from verification output data.

        Args:
            verifier_output: Output from verifier module.
            comparators: List of comparator used for verification.
            working_directory: Directory to store report.
            inference_data: Dictionary containing outputs of the model
            framework_activation_info: Dict containing info for framework activations
            target_activation_info (dict[str, ActivationInfo]): Target activation information
            tensor_mapping: dict containing mapping from source to target tensor name

        Returns:
            tuple: File paths to csv and json snooping report.
        """
        snooping_report = []
        for key, value in verifier_output.items():
            framework_activation = key[1]
            sanitized_framework_activation = Helper.transform_node_names(framework_activation)
            selected_fw_activation_info = framework_activation_info.get(
                sanitized_framework_activation, None
            )

            report_entry = {
                "Source Name": framework_activation,
                "Target Name": tensor_mapping[framework_activation],
                "Layer Type": value["op_type"],
                "Source Shape": selected_fw_activation_info.shape
                if selected_fw_activation_info
                else [],
                "Target Shape": value["dimensions"],
                "Source(Min, Max, Median)": selected_fw_activation_info.distribution
                if selected_fw_activation_info
                else [],
                "Target(Min, Max, Median)": target_activation_info[key[0]].distribution,
            }
            # Add comparator results
            for comparator in comparators:
                report_entry[comparator.name] = value[comparator.name]
            snooping_report.append(report_entry)

        snooping_report = pd.DataFrame(snooping_report)
        snooping_report = filter_snooping_report(snooping_report, inference_data)

        csv_snooper_report_file = working_directory / "oneshot_layerwise.csv"
        snooping_report.to_csv(csv_snooper_report_file, index=False)
        json_snooper_report_file = self._generate_json_report(snooping_report, working_directory)

        return csv_snooper_report_file, json_snooper_report_file

    def _generate_json_report(self, data_frame: pd.DataFrame, output_dir: Path) -> Path:
        """Generate a JSON version of the snooping report.

        Creates a structured JSON report from the DataFrame containing snooping results.
        The JSON format includes a header with version information and a list of layers
        with their comparison metrics.

        Args:
            data_frame (pd.DataFrame): DataFrame containing the snooping report data.
            output_dir (Path): Directory where the JSON report will be saved.

        Returns:
            Path: File path to json snooper report
        """
        # Convert DataFrame to json format
        json_layers = json.loads(data_frame.to_json(orient="records"))

        # Path of json snooping report
        json_report_path = output_dir / "oneshot_layerwise.json"

        new_layers = []
        for layer in json_layers:
            transformed_layer = {}
            comparators = {}

            for key, value in layer.items():
                if key in CSV_TO_JSON_FIELDS_MAP.keys():
                    transformed_layer[CSV_TO_JSON_FIELDS_MAP[key]] = value
                else:
                    # Handle comparator columns (e.g., "mse", "cosine", etc.)
                    comparators[key] = "NaN" if value is None else value

            transformed_layer["comparators"] = comparators
            new_layers.append(transformed_layer)

        # Create the final JSON structure with header metadata and layer data
        json_data = {
            "header": {
                "header_version": {"major": 0, "minor": 1, "patch": 0},
                "artifact_type": "ONESHOT_SNOOPING_REPORT",
                "algorithm": "oneshot",
                "version": {"major": 0, "minor": 1, "patch": 0},
            },
            "layers": new_layers,
        }

        # Write the JSON data to file
        dump_json(json_data, json_report_path)
        return json_report_path
