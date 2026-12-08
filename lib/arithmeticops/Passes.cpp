#include "arithmeticops/Passes.h"
#include "arithmeticops/ArithmeticOpsLowering.h"
#include "arithmeticops/arithmetic.h"
#include "arithmeticops/arithmeticop.h"
#include "arithmeticops/ArithmeticOpsFusion.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"

#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Dialect/Math/IR/Math.h"

namespace arithmetic {
#define GEN_PASS_DEF_CONVERTARITHMETICOPSTOSTANDARD
#define GEN_PASS_DEF_FUSEARITHMETICOPS
#include "arithmeticops/Passes.h.inc"
} // namespace arithmetic

using namespace mlir;

namespace {

struct ConvertArithmeticOpsToStandardPass
    : public arithmetic::impl::ConvertArithmeticOpsToStandardBase<
          ConvertArithmeticOpsToStandardPass> {
  void runOnOperation() override {
    MLIRContext *context = &getContext();
    ModuleOp module = getOperation();

    ConversionTarget target(*context);
    target.addLegalDialect<arith::ArithDialect, tensor::TensorDialect, math::MathDialect, linalg::LinalgDialect, tensor::TensorDialect>();
    target.addIllegalOp<arithmetic::addop, arithmetic::mulop,
                        arithmetic::addcmulop,
                        arithmetic::fusedAddMulop,
                        arithmetic::powerop,
                        arithmetic::reduceminop>();

    RewritePatternSet patterns(context);
    arithmetic::populateArithmeticOpsToStandardConversionPatterns(patterns);

    if (failed(applyPartialConversion(module, target, std::move(patterns))))
      signalPassFailure();
  }
};

struct FuseArithmeticOpsPass
    : public arithmetic::impl::FuseArithmeticOpsBase<FuseArithmeticOpsPass> {
  void runOnOperation() override {
    MLIRContext *context = &getContext();
    ModuleOp module = getOperation();

    RewritePatternSet patterns(context);
    arithmetic::populateArithmeticOpsFusionPatterns(patterns);

    if (failed(applyPatternsGreedily(module, std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace