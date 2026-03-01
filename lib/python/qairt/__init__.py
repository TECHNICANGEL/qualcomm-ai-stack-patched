# ==============================================================================
#
# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# All Rights Reserved.
# Confidential and Proprietary - Qualcomm Technologies, Inc.
#
# ==============================================================================

import inspect
import os
import sys
from pkgutil import extend_path as _qairt_extend_path

# Extend the package search path to support namespace packages
__path__ = _qairt_extend_path(__path__, __name__)


def _is_oelinux_platform():
    import platform

    if platform.system() != "Linux" or platform.machine() != "aarch64":
        return False

    try:
        with open("/etc/os-release", "r") as f:
            os_release = f.read().lower()
            oe_identifiers = ["qcom", "yocto", "poky", "openembedded", "oe-linux", "ubuntu"]

            for line in os_release.splitlines():
                if any(field in line for field in ["id=", "name=", "pretty_name="]):
                    if any(identifier in line for identifier in oe_identifiers):
                        return True
            return False
    except FileNotFoundError:
        return False


def include_development_only_imports():
    """
    Determine if development-only imports should be included.
    """
    runtime_only = os.environ.get("ENABLE_QAIRT_RUNTIME_IMPORTS_ONLY", None)
    if runtime_only is not None:
        return runtime_only.lower() != "true"
    return not _is_oelinux_platform()


def _setup_qairt_vm_env():
    """
    Set up the QAIRT DEV environment by checking QAIRT SDK installation and dependencies.
    If any issues are found, it attempts to fix them.
    This function also modifies environment variables to ensure the QAIRT SDK is correctly configured.
    If qairt_vm_factory cannot be imported, the function exits silently. (e.g. usage of Python APIs
    directly from QAIRT SDK)
    """
    try:
        from qairt.cli.qairt_vm.qairt_vm_factory import get_platform_qairt_vm
    except ImportError:
        return

    # If user already has a QAIRT_SDK_ROOT set, use that
    # Otherwise, use the default SDK root location at install location
    qairt_root_dir = os.environ.get("QAIRT_SDK_ROOT", None)
    qairt_vm = get_platform_qairt_vm(qairt_root_dir=qairt_root_dir)
    if len(qairt_vm.check_qairt_dev_env()):
        qairt_vm.fix()
    os.environ["QAIRT_SDK_ROOT"] = qairt_vm.qairt_root_dir
    os.environ["QNN_SDK_ROOT"] = qairt_vm.qairt_root_dir
    os.environ["LIBRARY_SEARCH_PATH"] = qairt_vm.qairt_os_lib_dir
    os.environ["PATH"] = qairt_vm.qairt_os_lib_dir + os.pathsep + os.environ["PATH"]
    # Prepend because we want to use qairt python libs before any other
    sys.path.insert(0, qairt_vm.qairt_py_lib_dir)
    # Extend the package search path to support qairt namespace in SDK
    global __path__
    __path__ = _qairt_extend_path(__path__, __name__)


# To avoid import errors when running the qairt-vm CLI tool,
# we delay importing qairt until it's actually needed, as some of its imports
# rely on modules from the SDK, which may not be available when running the CLI tool.
qairt_vm_cli_exe = any(
    "qairt-vm" in frame.filename or "qairt_vm" in frame.filename for frame in inspect.stack()
)

should_import_qairt = not qairt_vm_cli_exe

if should_import_qairt:
    # QAIRT setup
    is_test_env = any("test" in os.path.basename(frame.filename) for frame in inspect.stack())
    if not is_test_env:
        _setup_qairt_vm_env()

    from qairt.api._loader import load
    from qairt.api.compiled_model import CompiledModel
    from qairt.api.configs import (
        BackendType,
        Device,
        DeviceInfo,
        DevicePlatformType,
        DspArchitecture,
        ExecutionResult,
        RemoteDeviceIdentifier,
    )
    from qairt.api.executor import ExecutionConfig
    from qairt.api.model import Model
    from qairt.modules.cache_module import CacheInfo, CacheModule
    from qairt.modules.dlc_module import DlcModule
    from qairt.utils.asset_utils import AssetType

    if include_development_only_imports():
        from qairt.api.compiler._compile import compile
        from qairt.api.compiler.config import CompileConfig
        from qairt.api.converter._convert import convert
        from qairt.api.converter.converter_config import CalibrationConfig, ConverterConfig
        from qairt.api.profiler import Profiler
