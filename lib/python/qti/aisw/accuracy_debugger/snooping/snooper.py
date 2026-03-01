# =============================================================================
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# All rights reserved.
# Confidential and Proprietary - Qualcomm Technologies, Inc.
#
# =============================================================================

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from qti.aisw.accuracy_debugger.common_config import (
    ConverterInputArguments,
    InputSample,
    NetRunnerInputArguments,
    QuantizerInputArguments,
    RemoteHostDetails,
)
from qti.aisw.accuracy_debugger.framework_runner.framework_factory import get_framework_type
from qti.aisw.accuracy_debugger.inference_engine.qairt_inference_engine import (
    InferenceEngine,
    InferenceEngineInputConfig,
    InferenceEngineOutputConfig,
)
from qti.aisw.accuracy_debugger.model_snooper.config import (
    ModelSnooperInputConfig,
)
from qti.aisw.accuracy_debugger.snooping.snooper_utils import (
    ActivationInfo,
    convert_data,
)
from qti.aisw.accuracy_debugger.tensor_visualizer.visualizers import line_plot
from qti.aisw.tools.core.modules.api.definitions.common import BackendType
from qti.aisw.tools.core.modules.context_bin_gen.context_bin_gen_module import (
    GenerateConfig,
)
from qti.aisw.tools.core.utilities.comparators.comparator import Comparator
from qti.aisw.tools.core.utilities.comparators.mse import MSEComparator
from qti.aisw.tools.core.utilities.devices.api.device_definitions import (
    DevicePlatformType,
)
from qti.aisw.tools.core.utilities.framework.framework_manager import FrameworkManager
from qti.aisw.tools.core.utilities.framework.utils.helper import Helper
from qti.aisw.tools.core.utilities.verifier.verifier import TensorLayout, Verifier


class Snooper(ABC):
    """Abstract class for all the snooper algorithms."""

    def __init__(self, name: str, logger: logging.Logger):
        """Initializes the Snooper.

        Args:
            name (str): The name of the snooper algorithm
            logger (logging.Logger): A python logger instance
        """
        self.framework_type = None
        self._name = name
        self._logger = logger

    @abstractmethod
    def run(self, modelsnooper_input_config: ModelSnooperInputConfig) -> tuple[Path, Path]:
        """This is abstract method, and it should be implemented by the child class algorithms.

        Args:
            modelsnooper_input_config: Model Snooper input configuration.

        Returns:
           tuple: File paths to csv and json snooping report.
        """
        if modelsnooper_input_config.input_model:
            self.model = modelsnooper_input_config.input_model
            self.framework_type = get_framework_type(self.model)

    @abstractmethod
    def _generate_json_report(self, data_frame: pd.DataFrame, output_dir: Path) -> Path:
        """Generate a JSON version of the snooping report.

        Creates a structured JSON report from the DataFrame containing snooping results.
        The JSON format includes a header with version information and a list of layers
        with their comparison metrics.

        Args:
            data_frame (pd.DataFrame): DataFrame containing the snooping report data.
            output_dir (Path): Directory where the JSON report will be saved.

        Returns:
            Path: File path to json snooping report
        """

    @staticmethod
    def _load_input_tensors(
        input_tensors: list[InputSample] | dict[str, NDArray],
    ) -> dict[str, NDArray] | None:
        """Load input tensors from raw files to numpy arrays.

        Args:
            input_tensors: List of input tensors.

        Returns:
            dict[str, NDArray]: Dictionary of numpy arrays containing input tensor data.
        """
        if isinstance(input_tensors, list):
            input_tensors_dict = {}
            for tensor in input_tensors:
                dtype = tensor.data_type if tensor.data_type else np.float32
                input_tensors_dict[tensor.name] = np.resize(
                    np.fromfile(tensor.raw_file, dtype), tensor.dimensions
                )
            return input_tensors_dict
        else:
            return input_tensors

    def _resolve_unsupported_dtypes(
        self,
        input_tensors: list,
        input_sample: dict,
        quantizer_args: QuantizerInputArguments,
        output_dir: Path,
    ) -> tuple[dict, QuantizerInputArguments]:
        """Function to resolve unsupported data types in input tensors for the given backend
        Args:
            input_tensors: List of input tensors provided
            input_sample: Dict containing input tensor names and numpy data
            quantizer_args: Quantizer arguments
            output_dir: Output directory to store the results
        Returns:
            tuple: Updated Input sample and quantizer arguments
        """
        # Get unsupported tensors
        unsupported_tensor_names = [
            tensor.name
            for tensor in input_tensors
            if tensor.data_type and tensor.data_type != "float32"
        ]

        if not unsupported_tensor_names:
            return (input_sample, quantizer_args)

        # Update quantizer args
        if quantizer_args and quantizer_args.input_list:
            quantizer_args.input_list = convert_data(
                quantizer_args.input_list,
                [tensor.data_type for tensor in input_tensors],
                output_dir,
            )
        # Update input sample
        for tensor in unsupported_tensor_names:
            input_sample[tensor] = input_sample[tensor].astype(np.float32)

        return (input_sample, quantizer_args)

    def _generate_reference_data_with_framework(
        self,
        model: Path,
        inputs: dict[str, NDArray],
        dump_output_tensors: bool = False,
        output_dir: Optional[Path] = None,
    ) -> dict[str, NDArray]:
        """Generate golden reference outputs for the model using framework manager utility.

        Args:
            model: Path to model file.
            inputs: Dictionary of input tensors.
            dump_output_tensors: Boolean to indicate whether to dump output tensors.
            output_dir: Path to directory to store output tensors

        Returns:
            Dictionary containing reference outputs.
        """
        framework_manager = FrameworkManager(self._logger)
        framework_model = framework_manager.load(model)
        infer_shape = len(framework_model.graph.value_info) == 0
        reference_outputs = framework_manager.generate_intermediate_outputs(
            input_model=framework_model, input_data=inputs, infer_shape=infer_shape
        )
        if dump_output_tensors:
            if output_dir is None:
                raise ValueError(
                    "Output directory must be specified when dump_output_tensors is True."
                )
            output_dir = output_dir / "reference_output"
            Helper.save_output_to_file(reference_outputs, output_dir)

        return reference_outputs

    def _execute_inference(
        self,
        model: Path,
        converter_args: Optional[ConverterInputArguments] = None,
        quantizer_args: Optional[QuantizerInputArguments] = None,
        context_bin_args: Optional[GenerateConfig] = None,
        context_bin_backend_extension: Optional[Path | dict] = None,
        offline_prepare: Optional[bool] = None,
        net_runner_args: Optional[NetRunnerInputArguments] = None,
        net_run_backend_extension: Optional[Path | dict] = None,
        input_sample: Optional[dict[str, NDArray]] = None,
        backend: Optional[BackendType] = None,
        platform: Optional[DevicePlatformType] = None,
        remote_host_details: Optional[RemoteHostDetails] = None,
        working_directory: Optional[Path] = None,
        soc_model: str = "",
        dump_output_tensors: bool = False,
    ) -> InferenceEngineOutputConfig:
        """Compile and execute model using inference engine.

        Args:
            model: Path to model
            converter_args: Input arguments required by the converter module
            quantizer_args: Input arguments required by the quantizer module
            context_bin_args: Input arguments required by context_bin_gen module
            context_bin_backend_extension: Backend extension config file or dictionary for
                                           context binary generator.
            offline_prepare: Boolean to indicate offline prepare of graph
            net_runner_args: Input arguments required by the netrunner module
            net_run_backend_extension: Backend extension config file or dictionary for net-runner
            input_sample: Input to netrunner module
            backend: Backed type
            platform: Target platform
            remote_host_details: Details of remote host
            working_directory: Path to directory to store artifacts.
            soc_model : Name of SOC model on target device.
            dump_output_tensors: Boolean to indicate whether to dump output tensors.

        Returns:
            InferenceEngineOutputConfig: Inference engine output config containing inference data
                                         and artifacts like, converted dlc, quantized dlc and,
                                         context binary.

        """
        inf_engine_input_config = InferenceEngineInputConfig(
            input_model=model,
            converter_arguments=converter_args,
            quantizer_arguments=quantizer_args,
            context_bin_gen_arguments=context_bin_args,
            context_bin_backend_extension=context_bin_backend_extension,
            offline_prepare=offline_prepare,
            net_run_arguments=net_runner_args,
            net_run_input_data=input_sample,
            net_run_backend_extension=net_run_backend_extension,
            backend=backend,
            platform=platform,
            remote_host_details=remote_host_details,
            working_directory=working_directory,
            soc_model=soc_model,
            dump_output=dump_output_tensors,
        )
        inf_engine = InferenceEngine(self._logger)
        inf_output_config = inf_engine.run_inference_engine(inf_engine_input_config)
        return inf_output_config

    def _verify(
        self,
        reference_output: dict[str, NDArray],
        inference_output: dict[str, NDArray],
        dlc_file: Path,
        comparators: list[Comparator],
        graph_info: dict = None,
        is_qnn_golden_reference: bool = False,
    ) -> dict[tuple[str, str], dict[str, Any]]:
        """This method verifies the inference output with reference output using given comparators.

        Args:
            reference_output: Reference output.
            inference_output: Inference output.
            dlc_file: Path to dlc file.
            comparators: List of comparators.
            graph_info: Dictionary containing graph information like, tensor mapping,
                        graph structure and layout information.
            is_qnn_golden_reference: Whether given golden outputs are from QNN.

        Returns:
            dict: A dictionary containing the verification results for each comparator.
        """
        verifier = Verifier(comparators, logger=self._logger)
        verifier_output = verifier.verify_dictionary_of_tensors(
            reference_output,
            inference_output,
            dlc_file=dlc_file,
            graph_info=graph_info,
            disable_layout_transform=is_qnn_golden_reference,
        )
        return verifier_output

    @staticmethod
    def _load_data_from_directory(
        directory: Path, intermediate_outputs_info: dict = {}
    ) -> dict[str, NDArray]:
        """This method recursively visits the directory and loads raw files as numpy array.
        If intermediate_outputs_info dictionary is provided, then raw files will be loaded as per
        datatypes and shapes specified in the given dictionary.

        Args:
            directory: Path to directory containing raw files
            intermediate_outputs_info: A dictionary containing datatypes and shapes information

        Returns:
            dict: A dictionary mapping from file name to numpy array.
        """
        tensor_data = {}
        for file in directory.rglob("*.raw"):
            tensor_name = file.stem
            sanitized_tensor_name = Helper.transform_node_names(tensor_name)

            if sanitized_tensor_name in intermediate_outputs_info:
                dtype = intermediate_outputs_info[sanitized_tensor_name]["dtype"]
                shape = intermediate_outputs_info[sanitized_tensor_name]["shape"]
            else:
                dtype = np.float32
                shape = None

            numpy_tensor = np.fromfile(file, np.float32).astype(dtype)
            tensor_data[tensor_name] = numpy_tensor.reshape(shape) if shape else numpy_tensor

        return tensor_data

    def _plot_graphs(
        self, csv_path: Path, layer_names_column: str, comparator_columns: list, output_dir: Path
    ) -> None:
        """Plots graphs for verifiers/comparators scores present in the given CSV data.

        Args:
            csv_path: Path to the CSV snooper
            layer_names_column: The name of the column in the CSV that lists the names of the
                                layers in the model
            comparator_columns: List of comparator columns names in the given CSV
            output_dir: Output directory path
        """
        plots_save_dir = output_dir / "plots"
        plots_save_dir.mkdir(exist_ok=True)
        snooping_report_df = pd.read_csv(csv_path)

        for column in comparator_columns:
            try:
                self._logger.debug(f"Plotting graph for {column} scores...")
                line_plot(
                    x=snooping_report_df[layer_names_column],
                    y=[float(item) for item in snooping_report_df[column]],
                    plot_name=column,
                    save_dir=plots_save_dir,
                )
            except Exception as e:
                self._logger.warning(f"Plotting graph failed with error: {e}")

        self._logger.info(f"{self._name} report plots saved at {plots_save_dir}")

    def _get_profile_info(
        self, golden_output: dict[str, NDArray], dlc_path: Path
    ) -> tuple[dict[str, ActivationInfo], dict[str, ActivationInfo], dict]:
        """Reads profile_info.json from framework runner and layout_data to
        populate framework and target related tensor informations.

        Args:
            golden_output (dict[str, NDArray]): Dictionary of output name to numpy array
            dlc_path (Path): Path to DLC file.

        Returns:
            tuple[dict[str, ActivationInfo], dict[str, ActivationInfo], dict]: Returns
                the framework activation, target activation and layout info.
        """
        # Create Profile Info
        profile_info = {}
        for output_tensor_name, data in golden_output.items():
            santized_tensor_name = Helper.transform_node_names(output_tensor_name)

            if not data.size or data.dtype == bool:
                if data.size == 0:
                    profile_info[santized_tensor_name] = (
                        "-",
                        "-",
                        "-",
                        "-",
                        "-",
                    )
                else:
                    profile_info[santized_tensor_name] = (
                        str(data.dtype),
                        data.shape,
                        data.tolist(),
                        data.tolist(),
                        data.tolist(),
                    )
            else:
                profile_info[santized_tensor_name] = (
                    str(data.dtype),
                    data.shape,
                    round(np.min(data), 3),
                    round(np.max(data), 3),
                    round(np.median(data), 3),
                )

        framework_activation_info = {}
        for sanitized_activation_name, value in profile_info.items():
            activation_info = ActivationInfo(
                dtype=value[0], shape=value[1], distribution=tuple(value[2:])
            )
            framework_activation_info[sanitized_activation_name] = activation_info

        tensor_layout = TensorLayout()
        layout_info = tensor_layout.get_layout_info_from_dlc(dlc_path)

        target_activation_info = {}
        for sanitized_activation_name, value in layout_info.items():
            activation_info = ActivationInfo(dtype=None, shape=value["dims"], distribution=None)
            target_activation_info[sanitized_activation_name] = activation_info

        return framework_activation_info, target_activation_info, layout_info
