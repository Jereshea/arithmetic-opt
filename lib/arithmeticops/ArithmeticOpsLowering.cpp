// Reference:
// https://github.com/llvm/torch-mlir/blob/main/lib/Conversion/TorchToStablehlo/Basic.cpp

#include "arithmeticops/ArithmeticOpsLowering.h"
#include "arithmeticops/arithmeticop.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"

using namespace mlir;

namespace {

struct AddOpConverter : public OpConversionPattern<arithmetic::addop> {
  using OpConversionPattern<arithmetic::addop>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arithmetic::addop op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type element_type = getElementTypeOrSelf(op.getType());

    if (isa<IntegerType>(element_type)) {
      rewriter.replaceOpWithNewOp<arith::AddIOp>(op, adaptor.getVal1(),
                                                 adaptor.getVal2());
      return success();
    }

    if (isa<FloatType>(element_type)) {
      rewriter.replaceOpWithNewOp<arith::AddFOp>(op, adaptor.getVal1(),
                                                 adaptor.getVal2());
      return success();
    }

    return rewriter.notifyMatchFailure(op, "unsupported element type");
  }
};

struct MulOpConverter : public OpConversionPattern<arithmetic::mulop> {
  using OpConversionPattern<arithmetic::mulop>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arithmetic::mulop op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type element_type = getElementTypeOrSelf(op.getType());

    if (isa<IntegerType>(element_type)) {
      rewriter.replaceOpWithNewOp<arith::MulIOp>(op, adaptor.getVal1(),
                                                 adaptor.getVal2());
      return success();
    }

    if (isa<FloatType>(element_type)) {
      rewriter.replaceOpWithNewOp<arith::MulFOp>(op, adaptor.getVal1(),
                                                 adaptor.getVal2());
      return success();
    }

    return rewriter.notifyMatchFailure(op, "unsupported element type");
  }
};

struct AddcMulOpConverter : public OpConversionPattern<arithmetic::addcmulop> {
  using OpConversionPattern<arithmetic::addcmulop>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arithmetic::addcmulop op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    Location loc = op.getLoc();
    auto tensorType = cast<RankedTensorType>(op.getType());
    Type element_type = getElementTypeOrSelf(op.getType());

    // Splat scalar 'value' into a tensor of the same shape
    Value value_tensor =
        tensor::SplatOp::create(rewriter, loc, tensorType, adaptor.getValue());

    // input + value * (tensor1 * tensor2)
    if (isa<IntegerType>(element_type)) {
      Value tensors_product = arith::MulIOp::create(
          rewriter, loc, adaptor.getTensor1(), adaptor.getTensor2());
      Value value_tensors_product =
          arith::MulIOp::create(rewriter, loc, value_tensor, tensors_product);
      Value input_value_tensors_add = arith::AddIOp::create(
          rewriter, loc, adaptor.getInput(), value_tensors_product);

      rewriter.replaceOp(op, input_value_tensors_add);
      return success();
    }

    if (isa<FloatType>(element_type)) {
      Value tensors_product = arith::MulFOp::create(
          rewriter, loc, adaptor.getTensor1(), adaptor.getTensor2());
      Value value_tensors_product =
          arith::MulFOp::create(rewriter, loc, value_tensor, tensors_product);
      Value input_value_tensors_add = arith::AddFOp::create(
          rewriter, loc, adaptor.getInput(), value_tensors_product);

      rewriter.replaceOp(op, input_value_tensors_add);
      return success();
    }

    return rewriter.notifyMatchFailure(op, "unsupported element type");
  }
};

struct FusedAddMulOpConverter
    : public OpConversionPattern<arithmetic::fusedAddMulop> {
  using OpConversionPattern<arithmetic::fusedAddMulop>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arithmetic::fusedAddMulop op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Type element_type = getElementTypeOrSelf(op.getType());

    if (isa<IntegerType>(element_type)) {
      Value sum = arith::AddIOp::create(rewriter, loc, adaptor.getInput_1(),
                                        adaptor.getInput_2());
      rewriter.replaceOpWithNewOp<arith::MulIOp>(op, sum,
                                                 adaptor.getInput_3());
      return success();
    }

    if (isa<FloatType>(element_type)) {
      Value sum = arith::AddFOp::create(rewriter, loc, adaptor.getInput_1(),
                                        adaptor.getInput_2());
      rewriter.replaceOpWithNewOp<arith::MulFOp>(op, sum,
                                                 adaptor.getInput_3());
      return success();
    }

    return rewriter.notifyMatchFailure(op, "unsupported element type");
  }
};

// powerop lowers to math.powf (float outputs) or math.ipowi (integer outputs).
// Both math.powf and math.ipowi enforce SameOperandsAndResultType, so we cast
// element types to `outElemType` and splat any scalar operand to `outType`.
//
// Supported torch.pow overloads:
//   1. (tensor, tensor) -> e.g. (tensor<4xi32>, tensor<4xf32>) -> tensor<4xf32>
//   2. (tensor, scalar) -> e.g. (tensor<4xf32>, i32)         -> tensor<4xf32>
//   3. (scalar, tensor) -> e.g. (i32, tensor<4xf32>)         -> tensor<4xf32>
//
// References:
// https://github.com/llvm/llvm-project/blob/c1568852c9bb4fb6744014b44573f4f30892bf0a/mlir/include/mlir/Dialect/Math/IR/MathOps.td#L1008
// https://github.com/llvm/llvm-project/blob/c1568852c9bb4fb6744014b44573f4f30892bf0a/mlir/include/mlir/Dialect/Math/IR/MathOps.td#L87
struct PowerOpConverter : public OpConversionPattern<arithmetic::powerop> {
  using OpConversionPattern<arithmetic::powerop>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arithmetic::powerop op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    RankedTensorType outType = cast<RankedTensorType>(op.getType());
    Type outElemType = outType.getElementType();

    Value selfVal = adaptor.getSelf();    // Scalar OR RankedTensorType
    Value expVal = adaptor.getExponent(); // Scalar OR RankedTensorType

    // Normalizes either operand (`self` or `exponent`) to match `outType`:
    //   - If operand is a tensor: casts element type to `outElemType` (returning `outType`).
    //   - If operand is a scalar: casts scalar to `outElemType`, then emits `tensor.splat` to `outType`.
    auto normalizeOperandToOutTensor = [&](Value val) -> FailureOr<Value> {
      Type elemType = getElementTypeOrSelf(val.getType());
      bool isTensor = isa<RankedTensorType>(val.getType());
      Type targetType = isTensor ? Type(outType) : outElemType;

      // Case A: 'out' is Float (f16, bf16, f32, f64) -> prepares operands for math.powf
      if (isa<FloatType>(outElemType)) {
        if (isa<IntegerType>(elemType)) {
          // Example (tensor int -> float):
          //   "arithmeticops.power"(%self: tensor<4xi32>, %exp: tensor<4xf32>) -> tensor<4xf32>
          //   => %0 = arith.sitofp %self : tensor<4xi32> to tensor<4xf32>
          // Example (scalar int -> float + splat):
          //   "arithmeticops.power"(%self: i32, %exp: tensor<4xf32>) -> tensor<4xf32>
          //   => %0 = arith.sitofp %self : i32 to f32
          //   => %1 = tensor.splat %0 : tensor<4xf32>
          val = arith::SIToFPOp::create(rewriter, loc, targetType, val);
        } else if (isa<FloatType>(elemType) && elemType != outElemType) {
          unsigned srcWidth = elemType.getIntOrFloatBitWidth();
          unsigned dstWidth = outElemType.getIntOrFloatBitWidth();
          if (srcWidth < dstWidth) {
            // Example (narrower float f16 -> f32):
            //   "arithmeticops.power"(%self: tensor<4xf16>, %exp: f16) -> tensor<4xf32>
            //   => %0 = arith.extf %self : tensor<4xf16> to tensor<4xf32>
            //   => %1 = arith.extf %exp : f16 to f32; %2 = tensor.splat %1 : tensor<4xf32>
            val = arith::ExtFOp::create(rewriter, loc, targetType, val);
          } else if (srcWidth > dstWidth) {
            // Example (wider float f64 -> f32):
            //   "arithmeticops.power"(%self: tensor<4xf64>, %exp: f64) -> tensor<4xf32>
            //   => %0 = arith.truncf %self : tensor<4xf64> to tensor<4xf32>
            //   => %1 = arith.truncf %exp : f64 to f32; %2 = tensor.splat %1 : tensor<4xf32>
            val = arith::TruncFOp::create(rewriter, loc, targetType, val);
          } else {
            // Example (same bit-width, different float format bf16 -> f16 via f32):
            //   "arithmeticops.power"(%self: tensor<4xbf16>, %exp: bf16) -> tensor<4xf16>
            //   => %0 = arith.extf %self : tensor<4xbf16> to tensor<4xf32>
            //   => %1 = arith.truncf %0 : tensor<4xf32> to tensor<4xf16>
            Type f32Target =
                isTensor ? Type(RankedTensorType::get(outType.getShape(),
                                                      rewriter.getF32Type()))
                         : Type(rewriter.getF32Type());
            Value tmp = arith::ExtFOp::create(rewriter, loc, f32Target, val);
            val = arith::TruncFOp::create(rewriter, loc, targetType, tmp);
          }
        }

        if (!isTensor) {
          // Example (scalar float -> tensor splat):
          //   "arithmeticops.power"(%self: f32, %exp: tensor<4xf32>) -> tensor<4xf32>
          //   => %0 = tensor.splat %self : tensor<4xf32>
          val = tensor::SplatOp::create(rewriter, loc, outType, val);
        }
        return val;
      }

      // Case B: 'out' is Integer (i16, i32, i64) -> prepares operands for math.ipowi
      if (isa<IntegerType>(outElemType)) {
        if (isa<FloatType>(elemType)) {
          // Example (rejected):
          //   "arithmeticops.power"(%self: tensor<4xf32>, %exp: i32) -> tensor<4xi32>
          return rewriter.notifyMatchFailure(
              op, "float operand cannot produce integer output");
        }

        if (isa<IntegerType>(elemType) && elemType != outElemType) {
          unsigned srcWidth = elemType.getIntOrFloatBitWidth();
          unsigned dstWidth = outElemType.getIntOrFloatBitWidth();
          if (srcWidth < dstWidth) {
            // Example (narrower int i16 -> i32):
            //   "arithmeticops.power"(%self: tensor<4xi16>, %exp: i16) -> tensor<4xi32>
            //   => %0 = arith.extsi %self : tensor<4xi16> to tensor<4xi32>
            //   => %1 = arith.extsi %exp : i16 to i32; %2 = tensor.splat %1 : tensor<4xi32>
            val = arith::ExtSIOp::create(rewriter, loc, targetType, val);
          } else {
            // Example (wider int i64 -> i32):
            //   "arithmeticops.power"(%self: tensor<4xi64>, %exp: i64) -> tensor<4xi32>
            //   => %0 = arith.trunci %self : tensor<4xi64> to tensor<4xi32>
            //   => %1 = arith.trunci %exp : i64 to i32; %2 = tensor.splat %1 : tensor<4xi32>
            val = arith::TruncIOp::create(rewriter, loc, targetType, val);
          }
        }

        if (!isTensor) {
          // Example (scalar int -> tensor splat):
          //   "arithmeticops.power"(%self: i32, %exp: tensor<4xi32>) -> tensor<4xi32>
          //   => %0 = tensor.splat %self : tensor<4xi32>
          val = tensor::SplatOp::create(rewriter, loc, outType, val);
        }
        return val;
      }

      return rewriter.notifyMatchFailure(op, "unsupported element type");
    };

    FailureOr<Value> normSelf = normalizeOperandToOutTensor(selfVal);
    if (failed(normSelf))
      return failure();

    FailureOr<Value> normExp = normalizeOperandToOutTensor(expVal);
    if (failed(normExp))
      return failure();

    if (isa<FloatType>(outElemType)) {
      // Final lowering for float output:
      //   %res = math.powf %normSelf, %normExp : tensor<4xf32>
      rewriter.replaceOpWithNewOp<math::PowFOp>(op, *normSelf, *normExp);
      return success();
    }

    if (isa<IntegerType>(outElemType)) {
      // Final lowering for integer output:
      //   %res = math.ipowi %normSelf, %normExp : tensor<4xi32>
      rewriter.replaceOpWithNewOp<math::IPowIOp>(op, *normSelf, *normExp);
      return success();
    }

    return rewriter.notifyMatchFailure(op, "unsupported output element type");
  }
};

struct ReduceMinOpConverter
    : public OpConversionPattern<arithmetic::reduceminop> {
  using OpConversionPattern<arithmetic::reduceminop>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arithmetic::reduceminop op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {

    // Lowers: arithmetic.reduce_min -> linalg.reduce
    // Docs: https://mlir.llvm.org/docs/Dialects/Linalg/#linalgreduce-linalgreduceop
    // Op def: https://github.com/llvm/llvm-project/blob/c1568852c9bb4fb6744014b44573f4f30892bf0a/mlir/include/mlir/Dialect/Linalg/IR/LinalgStructuredOps.td#L364
    // Prepare the required operands (inputs, initialized outs accumulator, sorted
    // reduction dimensions, and combiner region) before constructing linalg::ReduceOp.

    // Operands: inputs
    Value input = adaptor.getInputTensor();

    Location loc = op.getLoc();
    auto inType = cast<RankedTensorType>(input.getType());
    Type elemType = inType.getElementType();
    int64_t rank = inType.getRank();

    // Operands: initialized outs accumulator (scalar identity value)
    Value initScalar;
    if (isa<FloatType>(elemType)) {
      auto floatType = cast<FloatType>(elemType);
      APFloat posInf =
          APFloat::getInf(floatType.getFloatSemantics(), false);
      FloatAttr initAttr = rewriter.getFloatAttr(floatType, posInf);
      initScalar = arith::ConstantOp::create(rewriter, loc, initAttr);
    } else if (isa<IntegerType>(elemType)) {
      auto intType = cast<IntegerType>(elemType);
      APInt maxSigned = APInt::getSignedMaxValue(intType.getWidth());
      IntegerAttr initAttr = rewriter.getIntegerAttr(intType, maxSigned);
      initScalar = arith::ConstantOp::create(rewriter, loc, initAttr);
    } else {
      return rewriter.notifyMatchFailure(op, "unsupported element type");
    }

    // Operands: sorted reduction dimensions
    SmallVector<int64_t> dims;
    SmallVector<bool> isReduced(rank, false);

    if (auto axisAttr = op.getAxis()) {
      for (int64_t rawAxis : *axisAttr) {
        int64_t normAxis = rawAxis < 0 ? rawAxis + rank : rawAxis;
        dims.push_back(normAxis);
        isReduced[normAxis] = true;
      }
      llvm::sort(dims); // linalg.reduce needs this in sorted order
    } else {
      for (int64_t i = 0; i < rank; ++i) {
        dims.push_back(i);
        isReduced[i] = true;
      }
    }

    // Build reduced shape & fill the accumulator tensor with +inf or INT_MAX
    SmallVector<int64_t> reducedShape;
    for (int64_t i = 0; i < rank; ++i) {
      if (!isReduced[i])
        reducedShape.push_back(inType.getDimSize(i));
    }

    Value emptyTensor =
        tensor::EmptyOp::create(rewriter, loc, reducedShape, elemType);
    Value filledTensor =
        linalg::FillOp::create(rewriter, loc, ValueRange{initScalar},
                               ValueRange{emptyTensor})
            .getResult(0);

    // Construct linalg.reduce with scalar min combiner region
    linalg::ReduceOp reduceOp = linalg::ReduceOp::create(
        rewriter, loc,
        /*inputs=*/ValueRange{input},
        /*inits=*/ValueRange{filledTensor},
        /*dimensions=*/dims,
        /*bodyBuilder=*/
        [&](OpBuilder &b, Location nestedLoc, ValueRange args) {
          Value minVal;
          if (isa<FloatType>(elemType)) {
            minVal = arith::MinimumFOp::create(b, nestedLoc, args[0], args[1]);
          } else {
            minVal = arith::MinSIOp::create(b, nestedLoc, args[0], args[1]);
          }
          linalg::YieldOp::create(b, nestedLoc, minVal);
        });

    Value result = reduceOp.getResult(0);

    // Re-insert size-1 axes if keepdims == true
    if (op.getKeepdims() && rank > 0) {
      RankedTensorType reducedType = cast<RankedTensorType>(result.getType());
      RankedTensorType outType = cast<RankedTensorType>(op.getOut().getType());
      std::optional<SmallVector<ReassociationIndices>> reassociation =
          getReassociationIndicesForReshape(reducedType, outType);
      if (!reassociation)
        return rewriter.notifyMatchFailure(
            op, "failed to compute reassociation for keepdims");

      result = tensor::ExpandShapeOp::create(rewriter, loc, outType, result,
                                             *reassociation);
    }

    rewriter.replaceOp(op, result);
    return success();
    }
  };
} // namespace

void arithmetic::populateArithmeticOpsToStandardConversionPatterns(
    RewritePatternSet &patterns) {
  patterns.add<AddOpConverter>(patterns.getContext());
  patterns.add<MulOpConverter>(patterns.getContext());
  patterns.add<AddcMulOpConverter>(patterns.getContext());
  patterns.add<FusedAddMulOpConverter>(patterns.getContext());
  patterns.add<PowerOpConverter>(patterns.getContext());
  patterns.add<ReduceMinOpConverter>(patterns.getContext());
}