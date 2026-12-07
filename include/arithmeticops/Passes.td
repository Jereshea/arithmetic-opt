// Reference: https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Pass/PassBase.td 
#ifndef ARITHMETICOPS_PASSES
#define ARITHMETICOPS_PASSES

include "mlir/Pass/PassBase.td"

def ConvertArithmeticOpsToStandard : Pass<"convert-arithmeticops-to-standard", "mlir::ModuleOp"> {
  let summary = "Lower arithmeticops dialect operations to standard MLIR dialects";
  let description = [{Converts custom operations in the `arithmeticops` dialect (`add`, `mul`, `addcmul`, `fusedaddmul`, `power`) into standard `arith`, `math`, and `tensor` dialect operations.}];
  let dependentDialects = ["mlir::arith::ArithDialect", "mlir::math::MathDialect", "mlir::tensor::TensorDialect"];
}

def FuseArithmeticOps : Pass<"fuse-arithmetic-ops", "mlir::ModuleOp"> {
  let summary = "Fuse producer-consumer arithmetic operations";
  let description = [{Fuses add followed by mul into arithmeticops.fused_add_mul.}];
}

#endif 