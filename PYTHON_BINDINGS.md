# Using Upstream MLIR Python Bindings with an Out-of-Tree Dialect Plugin

This guide explains how **upstream MLIR Python bindings** work under the hood and walks through how the `arithmeticops` dialect connects to upstream `mlir` (`mlir_core`) using an out-of-tree **Dialect & Pass Plugin (`ArithmeticOpsPlugin.so`)**—without duplicating MLIR's Python runtime or writing custom `nanobind` C++ wrappers.

| File Handling | Reference |
| :--- | :--- |
| **`.so` generation using plugin** | [`Sample code available here`](https://github.com/Jereshea/arithmetic-opt/tree/main/plugin) |
| **Test Files** | [`Sample code available here`](https://github.com/Jereshea/arithmetic-opt/tree/main/lit_tests/python) |

---

## Comparison: Upstream Plugin vs. Standalone Custom `nanobind` Approach

Before diving into the plugin setup, it helps to see what the earlier **standalone custom `nanobind` + C-API approach** (`mlir_arithmeticops`) required compared to the **upstream plugin approach** (`ArithmeticOpsPlugin.so`).

### Files Created in the Existing Standalone `nanobind` Approach
To build a standalone `mlir_arithmeticops` Python package (`add_mlir_python_modules`), the earlier `Standalone Custom nanobind Approach` required creating and maintaining four additional layers of files:

| File Handling | Reference |
| :--- | :--- |
| **C-API Headers (`include/arithmeticops-c/`):**<br>• `Dialects.h` (`MLIR_DECLARE_CAPI_DIALECT_REGISTRATION(ArithmeticOps, arithmeticops)`)<br>• `Passes.h` (`MLIR_CAPI_EXPORTED` pass registration hooks)<br>• `CMakeLists.txt` | [`Sample code available here`](https://github.com/Jereshea/arithmetic-opt/tree/custom-nanobind-bindings/include/arithmeticops-c) |
| **C-API Implementation (`lib/CAPI/`):**<br>• `Dialects.cpp` (`MLIR_DEFINE_CAPI_DIALECT_REGISTRATION` + bufferization/interface extensions)<br>• `Passes.cpp` (registering `arithmeticops` passes and upstream conversion passes)<br>• `CMakeLists.txt` (`add_mlir_public_c_api_library(ArithmeticOpsCAPI ...)`) | [`Sample code available here`](https://github.com/Jereshea/arithmetic-opt/tree/custom-nanobind-bindings/lib/CAPI) |
| **Custom `nanobind` C++ Extension & Python Wrapper (`python/`):**<br>• `ArithmeticOpsExtensionNanobind.cpp` (`NB_MODULE(_arithmeticopsDialectsNanobind, m)` exposing `register_dialects`)<br>• `mlir_arithmeticops/dialects/ArithmeticOps.td` (`mlir-tblgen` wrapper)<br>• `mlir_arithmeticops/dialects/arithmeticops.py` & `CMakeLists.txt` | [`Sample code available here`](https://github.com/Jereshea/arithmetic-opt/tree/custom-nanobind-bindings/python) |
| **Test Files (`test/`):**<br>• `add.py`, `mul.py`, `addcmul.py`, `fusedAddMul.py` (importing from `mlir_arithmeticops`) | [`Sample code available here`](https://github.com/Jereshea/arithmetic-opt/tree/custom-nanobind-bindings/test) |

### What Changed in the Upstream Plugin Approach
By using upstream `mlir_core` directly and loading `ArithmeticOpsPlugin.so`:
- **Removed:** `include/arithmeticops-c/`, `lib/CAPI/`, `python/`, and custom `nanobind` / `add_mlir_python_modules` CMake targets.
- **Added:** Only `plugin/ArithmeticOpsPlugin.cpp` and `plugin/CMakeLists.txt` (exposing `mlirGetDialectPluginInfo` and `mlirGetPassPluginInfo`), plus unified `lit_tests/python/*.py` tests run via `llvm-lit`.  

---

## 1. What Are Python Bindings?

A **Python binding** is a bridge that allows Python code to call into compiled C or C++ libraries.

In MLIR, the compiler core-IR data structures (`mlir::ModuleOp`, `mlir::Operation`, `mlir::Type`), the `PassManager`, and the LLVM `ExecutionEngine`-is implemented in C++. Python bindings expose these C++ capabilities as native Python modules (`mlir.ir`, `mlir.passmanager`, `mlir.execution_engine`), allowing you to:

1. **Construct or parse MLIR IR** containing both upstream dialects (`func`, `arith`, `tensor`) and your custom out-of-tree dialect (`arithmeticops`).
2. **Run optimization, fusion, and lowering passes** (`PassManager.parse(...)`).
3. **JIT-compile and execute MLIR on the CPU** (`ExecutionEngine`) and validate numerical results directly against Python libraries like **NumPy** and **PyTorch**.

---

## 2. How MLIR Connects Python to C++ (`nanobind` & Why C Instead of C++)

Upstream MLIR's Python package (`mlir_core`) does not bind directly to MLIR's C++ classes. Instead, it uses a **4-layer architecture** with a strict **C-ABI boundary** in the middle:

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ Layer 4: Upstream Python API (mlir.ir, mlir.passmanager, ExecutionEngine)│
│          Pure Python wrappers & PyCapsules (_CAPIPtr)                   │
├─────────────────────────────────────────────────────────────────────────┤
│ Layer 3: nanobind C++ Extension Modules (_mlir.so, _mlirExecutionEngine)│
│          Translates Python objects <-> C API handles (MlirContext, etc.)│
├═════════════════════════════════════════════════════════════════════════┤
│ Layer 2: MLIR C API (mlir-c/IR.h, mlir-c/Pass.h, DialectPlugin.h)       │
│          Stable C ABI boundary (extern "C", opaque pointers, structs)   │
├═════════════════════════════════════════════════════════════════════════┤
│ Layer 1: MLIR C++ Core & Out-of-Tree Dialect (C++ classes, templates)   │
│          mlir::MLIRContext, mlir::PassManager, arithmeticops::AddOp     │
└─────────────────────────────────────────────────────────────────────────┘
```

### How `nanobind` Fits In

[`nanobind`](https://github.com/wjakob/nanobind) is a lightweight C++ binding library (the modern successor to `pybind11`) used by upstream MLIR to build its compiled Python C-extensions (such as `_mlir.cpython-*.so` inside `mlir_core`).

* When you call `ctx = mlir.ir.Context()` in Python, `nanobind` invokes a C++ binding function inside `_mlir.so`.
* That binding function calls the MLIR C API (`mlirContextCreate()`), wraps the returned C handle (`MlirContext`) inside a Python object, and exposes its underlying pointer via a standard Python **`PyCapsule`** (`._CAPIPtr`).
* Similarly, `PassManager.parse(...)` and `ExecutionEngine(module)` cross through `nanobind` into MLIR's C API (`mlirPassManagerCreate`, `mlirExecutionEngineCreate`).

### Why C Instead of C++ at the Boundary?

You might wonder why MLIR inserts a C layer (`Layer 2`) between `nanobind` (`Layer 3`) and MLIR's C++ implementation (`Layer 1`) instead of binding C++ classes directly with `nanobind`:

1. **No Stable C++ ABI:** C++ does not standardize name mangling, vtable layouts, template instantiations (`llvm::ArrayRef`, `mlir::OpBuilder`), or STL memory layouts across different compilers (`gcc` vs. `clang`), standard libraries (`libstdc++` vs. `libc++`), or compiler flags. Mixing C++ binaries built with slightly different flags causes silent memory corruption or symbol lookup failures.
2. **Universal, Stable C ABI:** Plain C (`extern "C"`) has a rock-solid, platform-standardized Application Binary Interface (ABI). Passing opaque pointer structs (like `MlirContext` or `MlirDialectRegistry`) and plain function pointers across shared libraries (`.so` / `.dylib` / `.dll`) works reliably across compilers and versions.
3. **Dynamic Plugin Loading (`dlopen` / `dlsym`):** Because `DialectPlugin` and `PassPlugin` expose `extern "C"` entry points (`mlirGetDialectPluginInfo`, `mlirGetPassPluginInfo`), an already-compiled upstream `_mlir.so` binary can dynamically load an out-of-tree dialect `.so` at runtime without ever being recompiled against your dialect's C++ headers.
4. **Multi-Language Reuse:** Once a dialect or core feature is exposed through the C API, Python (`nanobind`), Rust, Swift, Julia, and C FFI (`ctypes`) can all share the exact same ABI boundary.

---

## 3. Out-of-Tree Plugin Architecture (`ArithmeticOpsPlugin.so`)

Instead of building a separate custom `nanobind` extension and cloning MLIR's Python package, `arithmetic-opt` compiles its dialect and passes into a single shared library: **`build/lib/ArithmeticOpsPlugin.so`**.

### Step 3a: C++ Plugin Entry Points (`plugin/ArithmeticOpsPlugin.cpp`)

MLIR defines two standard C-ABI plugin interfaces in `mlir/Tools/Plugins/`:
* **`DialectPlugin`** (`mlirGetDialectPluginInfo`): Registers `ArithmeticOpsDialect` into a `mlir::DialectRegistry`.
* **`PassPlugin`** (`mlirGetPassPluginInfo`): Registers `--fuse-arithmetic-ops` and `--convert-arithmeticops-to-standard` into MLIR's global pass registry.

```cpp
#include "arithmeticops/Passes.h"
#include "arithmeticops/arithmetic.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Tools/Plugins/DialectPlugin.h"
#include "mlir/Tools/Plugins/PassPlugin.h"
#include "llvm/Config/llvm-config.h"

using namespace mlir;

// 1. Dialect Plugin Hook (loaded via C ABI)
extern "C" LLVM_ATTRIBUTE_WEAK DialectPluginLibraryInfo
mlirGetDialectPluginInfo() {
  return {MLIR_PLUGIN_API_VERSION, "ArithmeticOps", LLVM_VERSION_STRING,
          [](DialectRegistry *registry) {
            registry->insert<arithmeticops::ArithmeticOpsDialect>();
          }};
}

// 2. Pass Plugin Hook (loaded via C ABI)
extern "C" LLVM_ATTRIBUTE_WEAK PassPluginLibraryInfo
mlirGetPassPluginInfo() {
  return {MLIR_PLUGIN_API_VERSION, "ArithmeticOpsPasses", LLVM_VERSION_STRING,
          []() { arithmeticops::registerArithmeticOpsPasses(); }};
}
```

### Step 3b: Building the Shared Library (`plugin/CMakeLists.txt`)

```cmake
add_mlir_library(ArithmeticOpsPlugin
  SHARED
  ArithmeticOpsPlugin.cpp

  DEPENDS
  MLIRArithmeticOpsIncGen

  LINK_LIBS PUBLIC
  MLIRArithmeticOps
  MLIRIR
  MLIRPass
  MLIRSupport
)
```

---

## 4. Connecting the Plugin to Upstream Python (`lit_tests/python/`)

Because upstream `mlir_core` does not yet expose a Python wrapper for `DialectPlugin::load()`, Python uses its built-in `ctypes` module (which speaks the exact same C ABI) to load `ArithmeticOpsPlugin.so` and attach it to an upstream `mlir.ir.DialectRegistry`. [`Sample code available here`](https://github.com/Jereshea/arithmetic-opt/blob/main/lit_tests/python/add.py)  

### Step 4a: Loading `ArithmeticOpsPlugin.so` via `ctypes`

1. **`RTLD_GLOBAL` Symbol Visibility:** Upstream `mlir._mlir_libs._mlir` is loaded with `RTLD_GLOBAL` so `ArithmeticOpsPlugin.so` resolves upstream MLIR symbols (`mlir::DialectRegistry`, `mlir::Pass`, etc.) from the active Python process without duplicate static registries.
2. **C Struct Mapping:** `_DialectPluginLibraryInfo` and `_PassPluginLibraryInfo` mirror the C structs in `DialectPlugin.h` and `PassPlugin.h` so `ctypes` knows how to unpack the return values of `mlirGetDialectPluginInfo()` and `mlirGetPassPluginInfo()`.
3. **`PyCapsule` Extraction:** `registry._CAPIPtr` holds the underlying `mlir::DialectRegistry *` inside a `PyCapsule` named `"mlir.ir.DialectRegistry._CAPIPtr"`. `PyCapsule_GetPointer` extracts that raw pointer so the plugin's C callback can insert `ArithmeticOpsDialect`.

```python
import ctypes
import os
import mlir._mlir_libs._mlir
from mlir.ir import Context, DialectRegistry, Location, Module


class _DialectPluginLibraryInfo(ctypes.Structure):
    _fields_ = [
        ("apiVersion", ctypes.c_uint32),
        ("pluginName", ctypes.c_char_p),
        ("pluginVersion", ctypes.c_char_p),
        ("registerDialectRegistryCallbacks", ctypes.CFUNCTYPE(None, ctypes.c_void_p)),
    ]


class _PassPluginLibraryInfo(ctypes.Structure):
    _fields_ = [
        ("apiVersion", ctypes.c_uint32),
        ("pluginName", ctypes.c_char_p),
        ("pluginVersion", ctypes.c_char_p),
        ("registerPassRegistryCallbacks", ctypes.CFUNCTYPE(None)),
    ]


def _load_plugin() -> DialectRegistry:
    plugin_path = os.path.abspath(
        os.path.join(
            os.path.dirname(__file__), "..", "..", "build", "lib", "ArithmeticOpsPlugin.so"
        )
    )
    # Ensure upstream MLIR symbols are globally visible to the plugin
    ctypes.CDLL(mlir._mlir_libs._mlir.__file__, mode=ctypes.RTLD_GLOBAL)
    lib = ctypes.CDLL(plugin_path, mode=ctypes.RTLD_GLOBAL)

    # Register custom passes (--fuse-arithmetic-ops, --convert-arithmeticops-to-standard)
    lib.mlirGetPassPluginInfo.restype = _PassPluginLibraryInfo
    lib.mlirGetPassPluginInfo().registerPassRegistryCallbacks()

    # Register ArithmeticOpsDialect into a DialectRegistry
    lib.mlirGetDialectPluginInfo.restype = _DialectPluginLibraryInfo
    dialect_info = lib.mlirGetDialectPluginInfo()

    registry = DialectRegistry()
    ctypes.pythonapi.PyCapsule_GetPointer.restype = ctypes.c_void_p
    ctypes.pythonapi.PyCapsule_GetPointer.argtypes = [
        ctypes.py_object,
        ctypes.c_char_p,
    ]
    raw_ptr = ctypes.pythonapi.PyCapsule_GetPointer(
        registry._CAPIPtr, b"mlir.ir.DialectRegistry._CAPIPtr"
    )
    dialect_info.registerDialectRegistryCallbacks(raw_ptr)
    return registry


PLUGIN_REGISTRY = _load_plugin()
```

### Step 4b: Parsing, Lowering, and JIT Execution (`ExecutionEngine`)

Once `PLUGIN_REGISTRY` is attached to `Context()`, the rest of the workflow uses standard upstream MLIR Python APIs (`Module.parse`, `PassManager.parse`, `ExecutionEngine`, and `mlir.runtime` memref helpers):

```python
import numpy as np
import torch
from mlir.passmanager import PassManager
from mlir.execution_engine import ExecutionEngine
from mlir.runtime import get_ranked_memref_descriptor, ranked_memref_to_numpy

# Ground-truth PyTorch computation: (a + b) * c
a_t = torch.randn((2, 3), dtype=torch.float32)
b_t = torch.randn((2, 3), dtype=torch.float32)
c_t = torch.randn((2, 3), dtype=torch.float32)
expected = torch.mul(torch.add(a_t, b_t), c_t)

with Context() as ctx, Location.unknown():
    ctx.append_dialect_registry(PLUGIN_REGISTRY)
    ctx.load_all_available_dialects()

    # 1. Parse MLIR containing custom arithmeticops ops
    module = Module.parse("""
    module {
      func.func @fused_fn(%a: tensor<2x3xf32>, %b: tensor<2x3xf32>, %c: tensor<2x3xf32>)
          -> tensor<2x3xf32> attributes { llvm.emit_c_interface } {
        %0 = "arithmeticops.add"(%a, %b) : (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
        %1 = "arithmeticops.mul"(%0, %c) : (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
        return %1 : tensor<2x3xf32>
      }
    }
    """)

    # 2. Run custom fusion + progressive lowering to LLVM dialect
    pipeline = (
        "builtin.module("
        "canonicalize,"
        "fuse-arithmetic-ops,"
        "convert-arithmeticops-to-standard,"
        "convert-elementwise-to-linalg,"
        "one-shot-bufferize{bufferize-function-boundaries},"
        "convert-linalg-to-loops,"
        "convert-scf-to-cf,"
        "convert-arith-to-llvm,"
        "finalize-memref-to-llvm,"
        "convert-func-to-llvm,"
        "convert-cf-to-llvm,"
        "reconcile-unrealized-casts"
        ")"
    )
    PassManager.parse(pipeline).run(module.operation)

    # 3. JIT compile and invoke via LLVM ExecutionEngine
    engine = ExecutionEngine(module)
    a_np = np.ascontiguousarray(a_t.numpy())
    b_np = np.ascontiguousarray(b_t.numpy())
    c_np = np.ascontiguousarray(c_t.numpy())
    ret_np = np.empty_like(a_np)

    a_desc = get_ranked_memref_descriptor(a_np)
    b_desc = get_ranked_memref_descriptor(b_np)
    c_desc = get_ranked_memref_descriptor(c_np)
    ret_desc = get_ranked_memref_descriptor(ret_np)

    engine.invoke(
        "fused_fn",
        ctypes.pointer(ctypes.pointer(ret_desc)),
        ctypes.pointer(ctypes.pointer(a_desc)),
        ctypes.pointer(ctypes.pointer(b_desc)),
        ctypes.pointer(ctypes.pointer(c_desc)),
    )

    # 4. Verify JIT output against PyTorch
    actual = torch.from_numpy(ranked_memref_to_numpy(ctypes.pointer(ret_desc)).copy())
    assert torch.allclose(actual, expected, atol=1e-5)
```

---

## 5. Running the Tests via `llvm-lit`

All Python tests in `lit_tests/python/` follow the upstream `execution_engine.py` pattern (`# RUN: %PYTHON %s | FileCheck %s` with `@run` test functions) and run alongside `lit_tests/mlir/*.mlir` under a single CMake target:

```bash
# Build arithmetic-opt + ArithmeticOpsPlugin.so and run all .mlir and .py tests
cmake --build build --target check-arithmetic
```

---

## 6. Comparison: Upstream Plugin Approach vs. Custom `nanobind` Package

| Aspect | Upstream `mlir_core` + Plugin `.so` (This Repo) | Custom `CAPI` + `nanobind` Package |
| :--- | :--- | :--- |
| **Python Runtime** | Reuses upstream `mlir` (`mlir.ir`, `mlir.execution_engine`) directly | Clones `MLIRPythonSources.Core` into a custom package (`mlir_<dialect>`) |
| **C++ Glue Required** | Only `plugin/ArithmeticOpsPlugin.cpp` (~25 lines) | `include/<dialect>-c/*.h`, `lib/CAPI/*.cpp`, `ExtensionNanobind.cpp`, `python/CMakeLists.txt` |
| **Build Time & Footprint** | Fast; builds a single small `ArithmeticOpsPlugin.so` | Slower; links a full duplicate `_mlir_libs` C-API shared library |
| **IR Construction in Python** | Parses MLIR text (`Module.parse`) or uses generic `Operation.create` | Generates typed Python op classes (`AddOp`, `MulOp`) via `mlir-tblgen -gen-python-op-bindings` |
| **Best Use Case** | Out-of-tree development, testing, and JIT verification against an existing LLVM/MLIR build | Distributing a standalone `pip` wheel or exposing Pythonic op builder APIs to end users |