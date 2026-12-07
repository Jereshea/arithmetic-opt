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
        a_torch = torch.randint(-100, 100, (), dtype=torch.int32)
        b_torch = torch.randint(-100, 100, (), dtype=torch.int32)
        c_torch = torch.randint(-100, 100, (), dtype=torch.int32)
        ctype = ctypes.c_int32
    else:
        a_torch = torch.randn((), dtype=torch.float32)
        b_torch = torch.randn((), dtype=torch.float32)
        c_torch = torch.randn((), dtype=torch.float32)
        ctype = ctypes.c_float

    expected_torch = torch.mul(torch.add(a_torch, b_torch), c_torch)

    with Context() as ctx, Location.unknown():
        ctx.append_dialect_registry(PLUGIN_REGISTRY)
        ctx.load_all_available_dialects()

        module = Module.parse(f"""
        module {{
          func.func @fused_fn(%a: {dtype_name}, %b: {dtype_name}, %c: {dtype_name})
              -> {dtype_name} attributes {{ llvm.emit_c_interface }} {{
            %0 = "arithmeticops.fusedaddmul"(%a, %b, %c)
                : ({dtype_name}, {dtype_name}, {dtype_name}) -> {dtype_name}
            return %0 : {dtype_name}
          }}
        }}
        """)

        lowerToLLVM(module, is_tensor=False)

        engine = ExecutionEngine(module)
        arg0 = ctype(a_torch.item())
        arg1 = ctype(b_torch.item())
        arg2 = ctype(c_torch.item())
        res = ctype(0)

        engine.invoke(
            "fused_fn",
            ctypes.pointer(arg0),
            ctypes.pointer(arg1),
            ctypes.pointer(arg2),
            ctypes.pointer(res),
        )
        actual = torch.tensor(res.value, dtype=expected_torch.dtype)

        if dtype_name == "i32":
            assert torch.equal(actual, expected_torch), (
                f"Mismatch for {dtype_name}: {actual} != {expected_torch}"
            )
        else:
            assert torch.allclose(actual, expected_torch, atol=1e-5), (
                f"Mismatch for {dtype_name}: {actual} != {expected_torch}"
            )

        print(
            f"[PASS] type={dtype_name}, shape=None | "
            f"actual={actual.tolist()} == expected={expected_torch.tolist()}"
        )


def _execute_tensor(dtype_name: str, shape: tuple):
    dims = "x".join(str(d) for d in shape)
    tensor_ty = f"tensor<{dims}x{dtype_name}>"

    if dtype_name == "i32":
        a_torch = torch.randint(-100, 100, shape, dtype=torch.int32)
        b_torch = torch.randint(-100, 100, shape, dtype=torch.int32)
        c_torch = torch.randint(-100, 100, shape, dtype=torch.int32)
    else:
        a_torch = torch.randn(shape, dtype=torch.float32)
        b_torch = torch.randn(shape, dtype=torch.float32)
        c_torch = torch.randn(shape, dtype=torch.float32)

    expected_torch = torch.mul(torch.add(a_torch, b_torch), c_torch)

    with Context() as ctx, Location.unknown():
        ctx.append_dialect_registry(PLUGIN_REGISTRY)
        ctx.load_all_available_dialects()

        module = Module.parse(f"""
        module {{
          func.func @fused_fn(%a: {tensor_ty}, %b: {tensor_ty}, %c: {tensor_ty})
              -> {tensor_ty} attributes {{ llvm.emit_c_interface }} {{
            %0 = "arithmeticops.fusedaddmul"(%a, %b, %c)
                : ({tensor_ty}, {tensor_ty}, {tensor_ty}) -> {tensor_ty}
            return %0 : {tensor_ty}
          }}
        }}
        """)

        lowerToLLVM(module, is_tensor=True)

        engine = ExecutionEngine(module)
        a_np = np.ascontiguousarray(a_torch.numpy())
        b_np = np.ascontiguousarray(b_torch.numpy())
        c_np = np.ascontiguousarray(c_torch.numpy())
        ret_np = np.empty_like(a_np)

        a_desc = get_ranked_memref_descriptor(a_np)
        b_desc = get_ranked_memref_descriptor(b_np)
        c_desc = get_ranked_memref_descriptor(c_np)
        ret_desc = get_ranked_memref_descriptor(ret_np)

        ret_arg = ctypes.pointer(ctypes.pointer(ret_desc))
        in0_arg = ctypes.pointer(ctypes.pointer(a_desc))
        in1_arg = ctypes.pointer(ctypes.pointer(b_desc))
        in2_arg = ctypes.pointer(ctypes.pointer(c_desc))

        engine.invoke("fused_fn", ret_arg, in0_arg, in1_arg, in2_arg)

        result_np = ranked_memref_to_numpy(ctypes.pointer(ret_desc))
        actual = torch.from_numpy(result_np.copy())

        if dtype_name == "i32":
            assert torch.equal(actual, expected_torch), (
                f"Mismatch for {dtype_name} {shape}: {actual} != {expected_torch}"
            )
        else:
            assert torch.allclose(actual, expected_torch, atol=1e-5), (
                f"Mismatch for {dtype_name} {shape}: {actual} != {expected_torch}"
            )

        print(
            f"[PASS] type={dtype_name}, shape={shape} | "
            f"actual={actual.tolist()} == expected={expected_torch.tolist()}"
        )


# CHECK-LABEL: TEST: testFusedAddMulScalarI32
# CHECK: [PASS] type=i32, shape=None
@run
def testFusedAddMulScalarI32():
    _execute_scalar("i32")


# CHECK-LABEL: TEST: testFusedAddMulScalarF32
# CHECK: [PASS] type=f32, shape=None
@run
def testFusedAddMulScalarF32():
    _execute_scalar("f32")


# CHECK-LABEL: TEST: testFusedAddMulTensorI32
# CHECK: [PASS] type=i32, shape=(4,)
@run
def testFusedAddMulTensorI32():
    _execute_tensor("i32", (4,))


# CHECK-LABEL: TEST: testFusedAddMulTensorF32
# CHECK: [PASS] type=f32, shape=(2, 3)
@run
def testFusedAddMulTensorF32():
    _execute_tensor("f32", (2, 3))