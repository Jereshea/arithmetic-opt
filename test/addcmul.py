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
from mlir_arithmeticops.dialects import func, arith, arithmeticops
from mlir_arithmeticops.runtime import (
    get_ranked_memref_descriptor,
    ranked_memref_to_numpy,
)

# Register custom dialect passes once
arithmeticops.register_passes()
REGISTRY = DialectRegistry()
register_dialects(REGISTRY)


def run_addcmul_case(dtype_name: str, shape=(2, 3), alpha=2):
    # 1. Generate random tensor inputs & PyTorch ground-truth reference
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
        ctx.append_dialect_registry(REGISTRY)
        arithmeticops.register_dialect(ctx)

        elem_ty = (
            IntegerType.get_signless(32)
            if dtype_name == "i32"
            else F32Type.get()
        )
        tensor_ty = RankedTensorType.get(shape, elem_ty)
        module = Module.create()

        # 2. Build IR: output = input + value * (tensor1 * tensor2)
        with InsertionPoint(module.body):
            @func.FuncOp.from_py_func(tensor_ty, tensor_ty, tensor_ty)
            def addcmul_fn(inp, t1, t2):
                alpha_scalar = arith.constant(elem_ty, alpha_val_py)
                res = arithmeticops.addcmulop(
                    tensor_ty, inp, alpha_scalar, t1, t2
                ).result
                return [res]

        addcmul_fn.func_op.attributes["llvm.emit_c_interface"] = UnitAttr.get()

        # 3. Lower custom dialect -> arith -> linalg -> bufferize -> loops -> llvm
        pipeline = (
            "builtin.module("
            "canonicalize,"
            "convert-arithmeticops-to-arith,"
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

        # 4. JIT compile & execute via ExecutionEngine
        engine = ExecutionEngine(module)

        inp_np = np.ascontiguousarray(inp_t.numpy())
        t1_np = np.ascontiguousarray(t1_t.numpy())
        t2_np = np.ascontiguousarray(t2_t.numpy())
        ret_np = np.empty_like(inp_np)

        # Keep descriptors alive in Python variables so GC doesn't free them
        inp_desc = get_ranked_memref_descriptor(inp_np)
        t1_desc = get_ranked_memref_descriptor(t1_np)
        t2_desc = get_ranked_memref_descriptor(t2_np)
        ret_desc = get_ranked_memref_descriptor(ret_np)

        # 2 levels of pointer for every !llvm.ptr parameter of _mlir_ciface_addcmul_fn
        ret_arg = ctypes.pointer(ctypes.pointer(ret_desc))
        in0_arg = ctypes.pointer(ctypes.pointer(inp_desc))
        in1_arg = ctypes.pointer(ctypes.pointer(t1_desc))
        in2_arg = ctypes.pointer(ctypes.pointer(t2_desc))

        # %arg0 = ret_arg, %arg1 = in0_arg, %arg2 = in1_arg, %arg3 = in2_arg
        engine.invoke("addcmul_fn", ret_arg, in0_arg, in1_arg, in2_arg)

        # Pass the 1-level pointer (ctypes.pointer(ret_desc)) to ranked_memref_to_numpy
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
            f"[PASS] addcmul type={dtype_name}, shape={shape}, value={alpha_val_py} | "
            f"actual={actual.tolist()} == expected={expected_torch.tolist()}"
        )


if __name__ == "__main__":
    run_addcmul_case("i32", shape=(4,), alpha=3)
    run_addcmul_case("f32", shape=(2, 3), alpha=1.5)