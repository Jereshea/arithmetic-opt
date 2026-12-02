import os
import lit.formats
from lit.llvm import llvm_config

# 1. Suite name and shell test format (reads // RUN: and # RUN: lines)
config.name = "ARITHMETIC_OPT"
config.test_format = lit.formats.ShTest(not llvm_config.use_lit_shell)

# 2. Discover both .mlir (in lit_tests/mlir) and .py (in lit_tests/python)
config.suffixes = [".mlir", ".py"]
config.excludes = ["lit.cfg.py", "lit.site.cfg.py"]

# 3. Where test source files and build outputs live
config.test_source_root = os.path.dirname(__file__)
config.test_exec_root = os.path.join(config.arithmetic_obj_root, "lit_tests")

# 4. Standard %s, %t, %p substitutions
llvm_config.use_default_substitutions()

# 5. Expose MLIR Python bindings and ArithmeticOpsPlugin.so to Python tests
llvm_config.with_environment(
    "PYTHONPATH",
    [
        os.path.join(
            config.llvm_obj_root,
            "tools",
            "mlir",
            "python_packages",
            "mlir_core",
        ),
        os.path.join(config.arithmetic_obj_root, "lib"),
    ],
    append_path=True,
)

# 6. Tweak the PATH and register tool substitutions
tool_dirs = [config.arithmetic_tools_dir, config.llvm_tools_dir]
tools = ["arithmetic-opt", "FileCheck"]
llvm_config.add_tool_substitutions(tools, tool_dirs)
config.substitutions.append(("%PYTHON", config.python_executable))