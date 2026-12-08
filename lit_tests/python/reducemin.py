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


def lower_to_llvm(module: Module):
    pipeline = (
        "builtin.module("
        "canonicalize,"
        "convert-arithmeticops-to-standard,"
        "convert-elementwise-to-linalg,"
        "one-shot-bufferize{bufferize-function-boundaries},"
        "convert-linalg-to-loops,"
        "expand-strided-metadata,"
        "convert-scf-to-cf,"
        "convert-arith-to-llvm,"
        "finalize-memref-to-llvm,"
        "convert-func-to-llvm,"
        "convert-cf-to-llvm,"
        "reconcile-unrealized-casts"
        ")"
    )
    PassManager.parse(pipeline).run(module.operation)


def _expected_shape(in_shape: tuple, axes: list[int], keepdims: bool) -> tuple:
    norm_axes = [a if a >= 0 else a + len(in_shape) for a in axes]
    out_dims = []
    for idx, dim in enumerate(in_shape):
        if idx in norm_axes:
            if keepdims:
                out_dims.append(1)
        else:
            out_dims.append(dim)
    return tuple(out_dims)


def _execute_reduce_min(
    dtype_name: str, in_shape: tuple, axes: list[int], keepdims: bool
):
    in_dims = "x".join(str(d) for d in in_shape)
    out_shape = _expected_shape(in_shape, axes, keepdims)
    out_dims = "x".join(str(d) for d in out_shape)

    in_tensor_ty = f"tensor<{in_dims}x{dtype_name}>" if in_dims else f"tensor<{dtype_name}>"
    out_tensor_ty = f"tensor<{out_dims}x{dtype_name}>" if out_dims else f"tensor<{dtype_name}>"
    axis_attr = f"array<i64: {', '.join(str(a) for a in axes)}>"
    keepdims_str = "true" if keepdims else "false"

    if dtype_name == "i32":
        x_torch = torch.randint(-100, 100, in_shape, dtype=torch.int32)
        expected_torch = torch.amin(x_torch, dim=axes, keepdim=keepdims)
    else:
        x_torch = torch.randn(in_shape, dtype=torch.float32)
        expected_torch = torch.amin(x_torch, dim=axes, keepdim=keepdims)

    with Context() as ctx, Location.unknown():
        ctx.append_dialect_registry(PLUGIN_REGISTRY)
        ctx.load_all_available_dialects()

        module = Module.parse(f"""
        module {{
          func.func @reduce_min_fn(%arg0: {in_tensor_ty})
              -> {out_tensor_ty} attributes {{ llvm.emit_c_interface }} {{
            %0 = "arithmeticops.reduce_min"(%arg0)
                <{{axis = {axis_attr}, keepdims = {keepdims_str}}}>
                : ({in_tensor_ty}) -> {out_tensor_ty}
            return %0 : {out_tensor_ty}
          }}
        }}
        """)

        lower_to_llvm(module)

        engine = ExecutionEngine(module)
        x_np = np.ascontiguousarray(x_torch.numpy())
        ret_np = np.empty(out_shape if out_shape else (), dtype=x_np.dtype)

        x_desc = get_ranked_memref_descriptor(x_np)
        ret_desc = get_ranked_memref_descriptor(ret_np)

        ret_arg = ctypes.pointer(ctypes.pointer(ret_desc))
        in0_arg = ctypes.pointer(ctypes.pointer(x_desc))

        engine.invoke("reduce_min_fn", ret_arg, in0_arg)

        if out_shape:
            result_np = ranked_memref_to_numpy(ctypes.pointer(ret_desc))
            actual = torch.from_numpy(result_np.copy()).reshape(expected_torch.shape)
        else:
            actual = torch.from_numpy(ret_np.copy()).reshape(expected_torch.shape)

        if dtype_name == "i32":
            assert torch.equal(actual, expected_torch), (
                f"Mismatch for {dtype_name} {in_shape} axis={axes} keepdims={keepdims}: "
                f"{actual} != {expected_torch}"
            )
        else:
            assert torch.allclose(actual, expected_torch, atol=1e-5), (
                f"Mismatch for {dtype_name} {in_shape} axis={axes} keepdims={keepdims}: "
                f"{actual} != {expected_torch}"
            )

        print(
            f"[PASS] type={dtype_name}, shape={in_shape}, axis={axes}, "
            f"keepdims={keepdims} | actual={actual.tolist()} == expected={expected_torch.tolist()}"
        )


# CHECK-LABEL: TEST: testReduceMinF32Axis1
# CHECK: [PASS] type=f32, shape=(2, 3), axis=[1], keepdims=False
@run
def testReduceMinF32Axis1():
    _execute_reduce_min("f32", (2, 3), [1], False)


# CHECK-LABEL: TEST: testReduceMinI32KeepdimsAxis0
# CHECK: [PASS] type=i32, shape=(2, 3), axis=[0], keepdims=True
@run
def testReduceMinI32KeepdimsAxis0():
    _execute_reduce_min("i32", (2, 3), [0], True)


# CHECK-LABEL: TEST: testReduceMinF32NegAxisKeepdims
# CHECK: [PASS] type=f32, shape=(2, 3, 4), axis=[-1], keepdims=True
@run
def testReduceMinF32NegAxisKeepdims():
    _execute_reduce_min("f32", (2, 3, 4), [-1], True)


# CHECK-LABEL: TEST: testReduceMinI32Axis0Keepdims
# CHECK: [PASS] type=i32, shape=(4,), axis=[0], keepdims=True
@run
def testReduceMinI32Axis0Keepdims():
    _execute_reduce_min("i32", (4,), [0], True)

# CHECK-LABEL: TEST: testReduceMinF32MultiAxisNoKeepdims
# CHECK: [PASS] type=f32, shape=(2, 3, 4), axis=[0, 2], keepdims=False
@run
def testReduceMinF32MultiAxisNoKeepdims():
    _execute_reduce_min("f32", (2, 3, 4), [0, 2], False)


# CHECK-LABEL: TEST: testReduceMinI32MultiAxisKeepdims
# CHECK: [PASS] type=i32, shape=(2, 3, 4), axis=[0, 2], keepdims=True
@run
def testReduceMinI32MultiAxisKeepdims():
    _execute_reduce_min("i32", (2, 3, 4), [0, 2], True)