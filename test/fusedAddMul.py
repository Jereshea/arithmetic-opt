import ctypes
import numpy as np
import torch

from mlir_arithmeticops.ir import (
    Context,
    DialectRegistry,
    Location,
    Module,
    InsertionPoint,
    IntegerType,
    F32Type,
    RankedTensorType,
    UnitAttr,
)
from mlir_arithmeticops.passmanager import PassManager
from mlir_arithmeticops.execution_engine import ExecutionEngine
from mlir_arithmeticops._mlir_libs._mlirRegisterEverything import (
    register_dialects,
)
from mlir_arithmeticops.dialects import func, arithmeticops
from mlir_arithmeticops.runtime import (
    get_ranked_memref_descriptor,
    ranked_memref_to_numpy,
)

# Register custom dialect passes once
arithmeticops.register_passes()
REGISTRY = DialectRegistry()
register_dialects(REGISTRY)


def get_mlir_type(dtype_name: str, shape=None):
    base = (
        IntegerType.get_signless(32)
        if dtype_name == "i32"
        else F32Type.get()
    )
    return RankedTensorType.get(shape, base) if shape is not None else base


def run_fused_add_mul_case(dtype_name: str, shape=None):
    is_tensor = shape is not None

    # 1. Generate 3 random inputs & PyTorch ground-truth reference: (a + b) * c
    if dtype_name == "i32":
        a_torch = torch.randint(-100, 100, shape or (), dtype=torch.int32)
        b_torch = torch.randint(-100, 100, shape or (), dtype=torch.int32)
        c_torch = torch.randint(-100, 100, shape or (), dtype=torch.int32)
    else:
        a_torch = torch.randn(shape or (), dtype=torch.float32)
        b_torch = torch.randn(shape or (), dtype=torch.float32)
        c_torch = torch.randn(shape or (), dtype=torch.float32)

    expected_torch = torch.mul(torch.add(a_torch, b_torch), c_torch)

    with Context() as ctx, Location.unknown():
        ctx.append_dialect_registry(REGISTRY)
        arithmeticops.register_dialect(ctx)

        mlir_ty = get_mlir_type(dtype_name, shape)
        module = Module.create()

        # 2. Build IR with 3 inputs (a, b, c)
        with InsertionPoint(module.body):
            @func.FuncOp.from_py_func(mlir_ty, mlir_ty, mlir_ty)
            def fused_fn(a, b, c):
                # Option A: Directly emit fusedAddMulop
                return [arithmeticops.fusedAddMulop(a, b, c).result]

                # Option B (to test fuse-arithmetic-ops pass): emit add + mul
                # added = arithmeticops.addop(a, b).result
                # return [arithmeticops.mulop(added, c).result]

        fused_fn.func_op.attributes["llvm.emit_c_interface"] = UnitAttr.get()

        # 3a. Run fusion pass first and print IR to verify fusion happened
        # print(f"=== BEFORE FUSION ({dtype_name}, {shape}) ===")
        # print(module)

        # PassManager.parse("builtin.module(canonicalize,fuse-arithmetic-ops)").run(
        #     module.operation
        # )

        # print(f"=== AFTER FUSION ({dtype_name}, {shape}) ===")
        # print(module)

        # 3b. Run the remaining lowering pipeline to LLVM
        if not is_tensor:
            pipeline = (
                "builtin.module("
                "convert-arithmeticops-to-arith,"
                "convert-arith-to-llvm,"
                "convert-func-to-llvm,"
                "reconcile-unrealized-casts"
                ")"
            )
        else:
            pipeline = (
                "builtin.module("
                "convert-arithmeticops-to-arith,"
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

        # 4. JIT compile & execute via ExecutionEngine
        engine = ExecutionEngine(module)

        if not is_tensor:
            ctype = ctypes.c_int32 if dtype_name == "i32" else ctypes.c_float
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
        else:
            a_np = np.ascontiguousarray(a_torch.numpy())
            b_np = np.ascontiguousarray(b_torch.numpy())
            c_np = np.ascontiguousarray(c_torch.numpy())
            ret_np = np.empty_like(a_np)

            # Keep descriptors alive in Python variables
            a_desc = get_ranked_memref_descriptor(a_np)
            b_desc = get_ranked_memref_descriptor(b_np)
            c_desc = get_ranked_memref_descriptor(c_np)
            ret_desc = get_ranked_memref_descriptor(ret_np)

            # 2 levels of pointer for every !llvm.ptr parameter of _mlir_ciface_fused_fn
            ret_arg = ctypes.pointer(ctypes.pointer(ret_desc))
            in0_arg = ctypes.pointer(ctypes.pointer(a_desc))
            in1_arg = ctypes.pointer(ctypes.pointer(b_desc))
            in2_arg = ctypes.pointer(ctypes.pointer(c_desc))

            # %arg0 = ret_arg, %arg1 = in0_arg, %arg2 = in1_arg, %arg3 = in2_arg
            engine.invoke("fused_fn", ret_arg, in0_arg, in1_arg, in2_arg)

            result_np = ranked_memref_to_numpy(ctypes.pointer(ret_desc))
            actual = torch.from_numpy(result_np.copy())

        # 5. Verify against PyTorch reference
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


if __name__ == "__main__":
    test_cases = [
        ("i32", None),       # I32 scalar
        ("f32", None),       # F32 scalar
        ("i32", (4,)),       # 1D I32Tensor
        ("f32", (2, 3)),     # 2D F32Tensor
    ]
    for dtype_name, shape in test_cases:
        run_fused_add_mul_case(dtype_name, shape)