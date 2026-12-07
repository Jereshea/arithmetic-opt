# This replicates the testing for https://docs.pytorch.org/docs/2.15/generated/torch.pow.html
# RUN: %PYTHON %s | FileCheck %s

import ctypes
import os
import numpy as np
import torch

import mlir._mlir_libs._mlir
from mlir.ir import Context, DialectRegistry, Location, Module
from mlir.passmanager import PassManager
from mlir.execution_engine import ExecutionEngine
from mlir.runtime import (
    get_ranked_memref_descriptor,
    ranked_memref_to_numpy,
)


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
            os.path.dirname(__file__),
            "..",
            "..",
            "build",
            "lib",
            "ArithmeticOpsPlugin.so",
        )
    )
    ctypes.CDLL(mlir._mlir_libs._mlir.__file__, mode=ctypes.RTLD_GLOBAL)
    lib = ctypes.CDLL(plugin_path, mode=ctypes.RTLD_GLOBAL)

    lib.mlirGetPassPluginInfo.restype = _PassPluginLibraryInfo
    lib.mlirGetPassPluginInfo().registerPassRegistryCallbacks()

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


def run(f):
    print("\nTEST:", f.__name__)
    f()
    return f


def lowerToLLVM(module: Module):
    pipeline = (
        "builtin.module("
        "canonicalize,"
        "convert-arithmeticops-to-standard,"
        "convert-elementwise-to-linalg,"
        "one-shot-bufferize{bufferize-function-boundaries},"
        "convert-linalg-to-loops,"
        "convert-math-to-funcs,"
        "convert-scf-to-cf,"
        "convert-math-to-llvm,"
        "convert-arith-to-llvm,"
        "finalize-memref-to-llvm,"
        "convert-func-to-llvm,"
        "convert-cf-to-llvm,"
        "reconcile-unrealized-casts"
        ")"
    )
    PassManager.parse(pipeline).run(module.operation)


def _run_hardcoded_power(self_val, exp_val, self_mlir_ty: str, exp_mlir_ty: str, out_mlir_ty: str, shape: tuple):
    expected_torch = torch.pow(self_val, exp_val).to(torch.float32)

    with Context() as ctx, Location.unknown():
        ctx.append_dialect_registry(PLUGIN_REGISTRY)
        ctx.load_all_available_dialects()

        module = Module.parse(f"""
        module {{
          func.func @power_fn(%self: {self_mlir_ty}, %exp: {exp_mlir_ty})
              -> {out_mlir_ty} attributes {{ llvm.emit_c_interface }} {{
            %0 = "arithmeticops.power"(%self, %exp) : ({self_mlir_ty}, {exp_mlir_ty}) -> {out_mlir_ty}
            return %0 : {out_mlir_ty}
          }}
        }}
        """)

        lowerToLLVM(module)

        engine = ExecutionEngine(module)
        ret_np = np.empty(shape, dtype=np.float32)
        ret_desc = get_ranked_memref_descriptor(ret_np)
        ret_arg = ctypes.pointer(ctypes.pointer(ret_desc))

        if isinstance(self_val, torch.Tensor):
            self_np = np.ascontiguousarray(self_val.numpy())
            self_desc = get_ranked_memref_descriptor(self_np)
            self_arg = ctypes.pointer(ctypes.pointer(self_desc))
        else:
            self_ctype = ctypes.c_int32(self_val) if self_mlir_ty == "i32" else ctypes.c_float(self_val)
            self_arg = ctypes.pointer(self_ctype)

        if isinstance(exp_val, torch.Tensor):
            exp_np = np.ascontiguousarray(exp_val.numpy())
            exp_desc = get_ranked_memref_descriptor(exp_np)
            exp_arg = ctypes.pointer(ctypes.pointer(exp_desc))
        else:
            exp_ctype = ctypes.c_int32(exp_val) if exp_mlir_ty == "i32" else ctypes.c_float(exp_val)
            exp_arg = ctypes.pointer(exp_ctype)

        engine.invoke("power_fn", ret_arg, self_arg, exp_arg)

        result_np = ranked_memref_to_numpy(ctypes.pointer(ret_desc))
        actual = torch.from_numpy(result_np.copy())

        assert torch.allclose(actual, expected_torch, rtol=1e-4, atol=1e-4), (
            f"Mismatch: {actual} != {expected_torch}"
        )

        rounded = [round(x, 4) for x in actual.tolist()]
        print(f"output: {rounded}")


# Example 1:
# a = tensor([ 0.4331,  1.2475,  0.6834, -0.2791])
# torch.pow(a, 2) -> tensor([ 0.1876,  1.5563,  0.4670,  0.0779])
# CHECK-LABEL: TEST: testDocExample1_TensorBaseScalarExp
# CHECK: output: [0.1876, 1.5563, 0.467, 0.0779]
@run
def testDocExample1_TensorBaseScalarExp():
    a = torch.tensor([0.4331, 1.2475, 0.6834, -0.2791], dtype=torch.float32)
    _run_hardcoded_power(a, 2, "tensor<4xf32>", "i32", "tensor<4xf32>", (4,))


# Example 2:
# a = torch.arange(1., 5.) -> tensor([1., 2., 3., 4.])
# exp = torch.arange(1., 5.) -> tensor([1., 2., 3., 4.])
# torch.pow(a, exp) -> tensor([1., 4., 27., 256.])
# CHECK-LABEL: TEST: testDocExample2_TensorBaseTensorExp
# CHECK: output: [1.0, 4.0, 27.0, 256.0]
@run
def testDocExample2_TensorBaseTensorExp():
    a = torch.arange(1.0, 5.0, dtype=torch.float32)
    exp = torch.arange(1.0, 5.0, dtype=torch.float32)
    _run_hardcoded_power(a, exp, "tensor<4xf32>", "tensor<4xf32>", "tensor<4xf32>", (4,))


# Example 3:
# base = 2
# exp = torch.arange(1., 5.) -> tensor([1., 2., 3., 4.])
# torch.pow(base, exp) -> tensor([2., 4., 8., 16.])
# CHECK-LABEL: TEST: testDocExample3_ScalarBaseTensorExp
# CHECK: output: [2.0, 4.0, 8.0, 16.0]
@run
def testDocExample3_ScalarBaseTensorExp():
    base = 2
    exp = torch.arange(1.0, 5.0, dtype=torch.float32)
    _run_hardcoded_power(base, exp, "i32", "tensor<4xf32>", "tensor<4xf32>", (4,))