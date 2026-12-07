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


# Upstream execution_engine.py test runner decorator
def run(f):
    print("\nTEST:", f.__name__)
    f()
    return f


def lowerToLLVM(module: Module, is_tensor: bool):
    if not is_tensor:
        pipeline = (
            "builtin.module("
            "convert-arithmeticops-to-standard,"
            "convert-arith-to-llvm,"
            "convert-func-to-llvm,"
            "reconcile-unrealized-casts"
            ")"
        )
    else:
        pipeline = (
            "builtin.module("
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


def _execute_scalar(dtype_name: str):
    if dtype_name == "i32":
        a_t = torch.randint(-100, 100, (), dtype=torch.int32)
        b_t = torch.randint(-100, 100, (), dtype=torch.int32)
        c_t = torch.randint(-100, 100, (), dtype=torch.int32)
        ctype = ctypes.c_int32
    else:
        a_t = torch.randn((), dtype=torch.float32)
        b_t = torch.randn((), dtype=torch.float32)
        c_t = torch.randn((), dtype=torch.float32)
        ctype = ctypes.c_float

    expected = torch.mul(torch.add(a_t, b_t), c_t)

    with Context() as ctx, Location.unknown():
        ctx.append_dialect_registry(PLUGIN_REGISTRY)
        ctx.load_all_available_dialects()

        module = Module.parse(f"""
        module {{
          func.func @fused_fn(%a: {dtype_name}, %b: {dtype_name}, %c: {dtype_name})
              -> {dtype_name} attributes {{ llvm.emit_c_interface }} {{
            %0 = "arithmeticops.add"(%a, %b) : ({dtype_name}, {dtype_name}) -> {dtype_name}
            %1 = "arithmeticops.mul"(%0, %c) : ({dtype_name}, {dtype_name}) -> {dtype_name}
            return %1 : {dtype_name}
          }}
        }}
        """)

        PassManager.parse("builtin.module(canonicalize,fuse-arithmetic-ops)").run(
            module.operation
        )
        print(module)

        lowerToLLVM(module, is_tensor=False)

        execution_engine = ExecutionEngine(module)
        arg0 = ctype(a_t.item())
        arg1 = ctype(b_t.item())
        arg2 = ctype(c_t.item())
        res = ctype(0)

        execution_engine.invoke(
            "fused_fn",
            ctypes.pointer(arg0),
            ctypes.pointer(arg1),
            ctypes.pointer(arg2),
            ctypes.pointer(res),
        )

        actual = torch.tensor(res.value, dtype=expected.dtype)
        if dtype_name == "i32":
            assert torch.equal(actual, expected), (
                f"Mismatch for {dtype_name}: {actual} != {expected}"
            )
        else:
            assert torch.allclose(actual, expected, atol=1e-5), (
                f"Mismatch for {dtype_name}: {actual} != {expected}"
            )

        print(
            f"[PASS] type={dtype_name}, shape=None | "
            f"actual={actual.tolist()} == expected={expected.tolist()}"
        )


def _execute_tensor(dtype_name: str, shape: tuple):
    dims = "x".join(str(d) for d in shape)
    tensor_ty = f"tensor<{dims}x{dtype_name}>"

    if dtype_name == "i32":
        a_t = torch.randint(-100, 100, shape, dtype=torch.int32)
        b_t = torch.randint(-100, 100, shape, dtype=torch.int32)
        c_t = torch.randint(-100, 100, shape, dtype=torch.int32)
    else:
        a_t = torch.randn(shape, dtype=torch.float32)
        b_t = torch.randn(shape, dtype=torch.float32)
        c_t = torch.randn(shape, dtype=torch.float32)

    expected = torch.mul(torch.add(a_t, b_t), c_t)

    with Context() as ctx, Location.unknown():
        ctx.append_dialect_registry(PLUGIN_REGISTRY)
        ctx.load_all_available_dialects()

        module = Module.parse(f"""
        module {{
          func.func @fused_fn(%a: {tensor_ty}, %b: {tensor_ty}, %c: {tensor_ty})
              -> {tensor_ty} attributes {{ llvm.emit_c_interface }} {{
            %0 = "arithmeticops.add"(%a, %b) : ({tensor_ty}, {tensor_ty}) -> {tensor_ty}
            %1 = "arithmeticops.mul"(%0, %c) : ({tensor_ty}, {tensor_ty}) -> {tensor_ty}
            return %1 : {tensor_ty}
          }}
        }}
        """)

        PassManager.parse("builtin.module(canonicalize,fuse-arithmetic-ops)").run(
            module.operation
        )
        print(module)

        lowerToLLVM(module, is_tensor=True)

        execution_engine = ExecutionEngine(module)
        a_np = np.ascontiguousarray(a_t.numpy())
        b_np = np.ascontiguousarray(b_t.numpy())
        c_np = np.ascontiguousarray(c_t.numpy())
        ret_np = np.empty_like(a_np)

        a_memref = get_ranked_memref_descriptor(a_np)
        b_memref = get_ranked_memref_descriptor(b_np)
        c_memref = get_ranked_memref_descriptor(c_np)
        ret_memref = get_ranked_memref_descriptor(ret_np)

        execution_engine.invoke(
            "fused_fn",
            ctypes.pointer(ctypes.pointer(ret_memref)),
            ctypes.pointer(ctypes.pointer(a_memref)),
            ctypes.pointer(ctypes.pointer(b_memref)),
            ctypes.pointer(ctypes.pointer(c_memref)),
        )

        actual = torch.from_numpy(
            ranked_memref_to_numpy(ctypes.pointer(ret_memref)).copy()
        )
        if dtype_name == "i32":
            assert torch.equal(actual, expected), (
                f"Mismatch for {dtype_name} {shape}: {actual} != {expected}"
            )
        else:
            assert torch.allclose(actual, expected, atol=1e-5), (
                f"Mismatch for {dtype_name} {shape}: {actual} != {expected}"
            )

        print(
            f"[PASS] type={dtype_name}, shape={shape} | "
            f"actual={actual.tolist()} == expected={expected.tolist()}"
        )


# CHECK-LABEL: TEST: testFuseScalarI32
# CHECK: "arithmeticops.fusedaddmul"(%arg0, %arg1, %arg2) : (i32, i32, i32) -> i32
# CHECK: [PASS] type=i32, shape=None
@run
def testFuseScalarI32():
    _execute_scalar("i32")


# CHECK-LABEL: TEST: testFuseScalarF32
# CHECK: "arithmeticops.fusedaddmul"(%arg0, %arg1, %arg2) : (f32, f32, f32) -> f32
# CHECK: [PASS] type=f32, shape=None
@run
def testFuseScalarF32():
    _execute_scalar("f32")


# CHECK-LABEL: TEST: testFuseTensorI32
# CHECK: "arithmeticops.fusedaddmul"(%arg0, %arg1, %arg2) : (tensor<4xi32>, tensor<4xi32>, tensor<4xi32>) -> tensor<4xi32>
# CHECK: [PASS] type=i32, shape=(4,)
@run
def testFuseTensorI32():
    _execute_tensor("i32", (4,))


# CHECK-LABEL: TEST: testFuseTensorF32
# CHECK: "arithmeticops.fusedaddmul"(%arg0, %arg1, %arg2) : (tensor<2x3xf32>, tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
# CHECK: [PASS] type=f32, shape=(2, 3)
@run
def testFuseTensorF32():
    _execute_tensor("f32", (2, 3))