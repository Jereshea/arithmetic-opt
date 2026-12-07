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
        "convert-tensor-to-linalg,"
        "one-shot-bufferize{bufferize-function-boundaries},"
        "convert-linalg-to-loops,"
        "expand-strided-metadata,"
        "lower-affine,"
        "convert-scf-to-cf,"
        "convert-arith-to-llvm,"
        "convert-index-to-llvm,"
        "finalize-memref-to-llvm,"
        "convert-func-to-llvm,"
        "convert-cf-to-llvm,"
        "reconcile-unrealized-casts"
        ")"
    )
    PassManager.parse(pipeline).run(module.operation)


def _execute_addcmul(dtype_name: str, shape: tuple, alpha):
    dims = "x".join(str(d) for d in shape)
    tensor_ty = f"tensor<{dims}x{dtype_name}>"

    if dtype_name == "i32":
        alpha_val_py = int(alpha)
        inp_t = torch.randint(-50, 50, shape, dtype=torch.int32)
        t1_t = torch.randint(-50, 50, shape, dtype=torch.int32)
        t2_t = torch.randint(-50, 50, shape, dtype=torch.int32)
    else:
        alpha_val_py = float(alpha)
        inp_t = torch.randn(shape, dtype=torch.float32)
        t1_t = torch.randn(shape, dtype=torch.float32)
        t2_t = torch.randn(shape, dtype=torch.float32)

    expected_torch = torch.addcmul(inp_t, t1_t, t2_t, value=alpha_val_py)

    with Context() as ctx, Location.unknown():
        ctx.append_dialect_registry(PLUGIN_REGISTRY)
        ctx.load_all_available_dialects()

        module = Module.parse(f"""
        module {{
          func.func @addcmul_fn(%inp: {tensor_ty}, %t1: {tensor_ty}, %t2: {tensor_ty})
              -> {tensor_ty} attributes {{ llvm.emit_c_interface }} {{
            %alpha = arith.constant {alpha_val_py} : {dtype_name}
            %0 = "arithmeticops.addcmul"(%inp, %alpha, %t1, %t2)
                : ({tensor_ty}, {dtype_name}, {tensor_ty}, {tensor_ty}) -> {tensor_ty}
            return %0 : {tensor_ty}
          }}
        }}
        """)

        lowerToLLVM(module)

        engine = ExecutionEngine(module)

        inp_np = np.ascontiguousarray(inp_t.numpy())
        t1_np = np.ascontiguousarray(t1_t.numpy())
        t2_np = np.ascontiguousarray(t2_t.numpy())
        ret_np = np.empty_like(inp_np)

        inp_desc = get_ranked_memref_descriptor(inp_np)
        t1_desc = get_ranked_memref_descriptor(t1_np)
        t2_desc = get_ranked_memref_descriptor(t2_np)
        ret_desc = get_ranked_memref_descriptor(ret_np)

        ret_arg = ctypes.pointer(ctypes.pointer(ret_desc))
        in0_arg = ctypes.pointer(ctypes.pointer(inp_desc))
        in1_arg = ctypes.pointer(ctypes.pointer(t1_desc))
        in2_arg = ctypes.pointer(ctypes.pointer(t2_desc))

        engine.invoke("addcmul_fn", ret_arg, in0_arg, in1_arg, in2_arg)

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
            f"[PASS] addcmul type={dtype_name}, shape={shape}, value={alpha_val_py} | "
            f"actual={actual.tolist()} == expected={expected_torch.tolist()}"
        )


# CHECK-LABEL: TEST: testAddcmulTensorI32
# CHECK: [PASS] addcmul type=i32, shape=(4,), value=3
@run
def testAddcmulTensorI32():
    _execute_addcmul("i32", shape=(4,), alpha=3)


# CHECK-LABEL: TEST: testAddcmulTensorF32
# CHECK: [PASS] addcmul type=f32, shape=(2, 3), value=1.5
@run
def testAddcmulTensorF32():
    _execute_addcmul("f32", shape=(2, 3), alpha=1.5)