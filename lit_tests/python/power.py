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


def execute_power(
    self_dtype: str,
    exp_dtype: str,
    out_dtype: str,
    shape: tuple,
    self_is_tensor: bool = True,
    exp_is_tensor: bool = True,
):
    assert self_is_tensor or exp_is_tensor, "At least one operand must be a tensor"

    dims = "x".join(str(d) for d in shape)
    self_mlir_ty = f"tensor<{dims}x{self_dtype}>" if self_is_tensor else self_dtype
    exp_mlir_ty = f"tensor<{dims}x{exp_dtype}>" if exp_is_tensor else exp_dtype
    out_tensor_ty = f"tensor<{dims}x{out_dtype}>"

    # Generate safe inputs (avoid negative base with fractional exponent or overflow)
    if self_is_tensor:
        if self_dtype == "i32":
            self_torch = torch.randint(1, 5, shape, dtype=torch.int32)
        else:
            self_torch = torch.empty(shape, dtype=torch.float32).uniform_(0.5, 3.0)
        self_py_or_tensor = self_torch
    else:
        if self_dtype == "i32":
            self_torch = torch.randint(1, 5, (), dtype=torch.int32)
            self_ctype = ctypes.c_int32(self_torch.item())
        else:
            self_torch = torch.empty((), dtype=torch.float32).uniform_(0.5, 3.0)
            self_ctype = ctypes.c_float(self_torch.item())
        self_py_or_tensor = self_torch.item()

    if exp_is_tensor:
        if exp_dtype == "i32":
            exp_torch = torch.randint(0, 5, shape, dtype=torch.int32)
        else:
            exp_torch = torch.empty(shape, dtype=torch.float32).uniform_(0.5, 3.0)
        exp_py_or_tensor = exp_torch
    else:
        if exp_dtype == "i32":
            exp_torch = torch.randint(0, 5, (), dtype=torch.int32)
            exp_ctype = ctypes.c_int32(exp_torch.item())
        else:
            exp_torch = torch.empty((), dtype=torch.float32).uniform_(0.5, 3.0)
            exp_ctype = ctypes.c_float(exp_torch.item())
        exp_py_or_tensor = exp_torch.item()

    expected_torch = torch.pow(self_py_or_tensor, exp_py_or_tensor)
    if out_dtype == "i32":
        expected_torch = expected_torch.to(torch.int32)
    else:
        expected_torch = expected_torch.to(torch.float32)

    with Context() as ctx, Location.unknown():
        ctx.append_dialect_registry(PLUGIN_REGISTRY)
        ctx.load_all_available_dialects()

        module = Module.parse(f"""
        module {{
          func.func @power_fn(%self: {self_mlir_ty}, %exp: {exp_mlir_ty})
              -> {out_tensor_ty} attributes {{ llvm.emit_c_interface }} {{
            %0 = "arithmeticops.power"(%self, %exp) : ({self_mlir_ty}, {exp_mlir_ty}) -> {out_tensor_ty}
            return %0 : {out_tensor_ty}
          }}
        }}
        """)

        lowerToLLVM(module)

        engine = ExecutionEngine(module)
        ret_np = np.empty(shape, dtype=np.int32 if out_dtype == "i32" else np.float32)
        ret_desc = get_ranked_memref_descriptor(ret_np)
        ret_arg = ctypes.pointer(ctypes.pointer(ret_desc))

        if self_is_tensor:
            self_np = np.ascontiguousarray(self_torch.numpy())
            self_desc = get_ranked_memref_descriptor(self_np)
            self_arg = ctypes.pointer(ctypes.pointer(self_desc))
        else:
            self_arg = ctypes.pointer(self_ctype)

        if exp_is_tensor:
            exp_np = np.ascontiguousarray(exp_torch.numpy())
            exp_desc = get_ranked_memref_descriptor(exp_np)
            exp_arg = ctypes.pointer(ctypes.pointer(exp_desc))
        else:
            exp_arg = ctypes.pointer(exp_ctype)

        engine.invoke("power_fn", ret_arg, self_arg, exp_arg)

        result_np = ranked_memref_to_numpy(ctypes.pointer(ret_desc))
        actual = torch.from_numpy(result_np.copy())

        if out_dtype == "i32":
            assert torch.equal(actual, expected_torch), (
                f"Mismatch for ({self_dtype}, {exp_dtype}) -> {out_dtype} {shape}: "
                f"{actual} != {expected_torch}"
            )
        else:
            assert torch.allclose(actual, expected_torch, rtol=1e-4, atol=1e-4), (
                f"Mismatch for ({self_dtype}, {exp_dtype}) -> {out_dtype} {shape}: "
                f"{actual} != {expected_torch}"
            )

        print(
            f"[PASS] self={self_dtype}({'tensor' if self_is_tensor else 'scalar'}), "
            f"exp={exp_dtype}({'tensor' if exp_is_tensor else 'scalar'}), "
            f"out={out_dtype}, shape={shape} | "
            f"actual={actual.tolist()} == expected={expected_torch.tolist()}"
        )


# --- Case 1: Tensor base + Tensor exponent ---


# CHECK-LABEL: TEST: testPowerI32_1D_TensorTensor
# CHECK: [PASS] self=i32(tensor), exp=i32(tensor), out=i32, shape=(4,)
@run
def testPowerI32_1D_TensorTensor():
    execute_power("i32", "i32", "i32", (4,), self_is_tensor=True, exp_is_tensor=True)


# CHECK-LABEL: TEST: testPowerF32_1D_TensorTensor
# CHECK: [PASS] self=f32(tensor), exp=f32(tensor), out=f32, shape=(4,)
@run
def testPowerF32_1D_TensorTensor():
    execute_power("f32", "f32", "f32", (4,), self_is_tensor=True, exp_is_tensor=True)


# --- Case 2: Tensor base + Scalar exponent ---


# CHECK-LABEL: TEST: testPowerI32_1D_TensorScalar
# CHECK: [PASS] self=i32(tensor), exp=i32(scalar), out=i32, shape=(4,)
@run
def testPowerI32_1D_TensorScalar():
    execute_power("i32", "i32", "i32", (4,), self_is_tensor=True, exp_is_tensor=False)


# CHECK-LABEL: TEST: testPowerF32_2D_TensorScalar
# CHECK: [PASS] self=f32(tensor), exp=f32(scalar), out=f32, shape=(2, 3)
@run
def testPowerF32_2D_TensorScalar():
    execute_power("f32", "f32", "f32", (2, 3), self_is_tensor=True, exp_is_tensor=False)


# CHECK-LABEL: TEST: testPowerF32BaseIntScalarExp
# CHECK: [PASS] self=f32(tensor), exp=i32(scalar), out=f32, shape=(4,)
@run
def testPowerF32BaseIntScalarExp():
    execute_power("f32", "i32", "f32", (4,), self_is_tensor=True, exp_is_tensor=False)


# --- Case 3: Scalar base + Tensor exponent ---


# CHECK-LABEL: TEST: testPowerI32_1D_ScalarTensor
# CHECK: [PASS] self=i32(scalar), exp=i32(tensor), out=i32, shape=(4,)
@run
def testPowerI32_1D_ScalarTensor():
    execute_power("i32", "i32", "i32", (4,), self_is_tensor=False, exp_is_tensor=True)


# CHECK-LABEL: TEST: testPowerF32_2D_ScalarTensor
# CHECK: [PASS] self=f32(scalar), exp=f32(tensor), out=f32, shape=(2, 3)
@run
def testPowerF32_2D_ScalarTensor():
    execute_power("f32", "f32", "f32", (2, 3), self_is_tensor=False, exp_is_tensor=True)


# CHECK-LABEL: TEST: testPowerScalarIntBaseTensorF32Exp
# CHECK: [PASS] self=i32(scalar), exp=f32(tensor), out=f32, shape=(2, 3)
@run
def testPowerScalarIntBaseTensorF32Exp():
    execute_power("i32", "f32", "f32", (2, 3), self_is_tensor=False, exp_is_tensor=True)