#include "arithmeticops/arithmeticop.h"
#include "arithmeticops/arithmetic.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/TypeUtilities.h"
using namespace mlir;
#define GET_OP_CLASSES
#include "arithmeticops/arithmeticops.cpp.inc"

LogicalResult arithmetic::powerop::verify() {
  RankedTensorType outType = cast<RankedTensorType>(getOut().getType());
  Type outElemType = outType.getElementType();

  RankedTensorType selfTensorType =
      dyn_cast<RankedTensorType>(getSelf().getType());
  RankedTensorType expTensorType =
      dyn_cast<RankedTensorType>(getExponent().getType());

  // 1. At least one operand must be a ranked tensor (matches torch.pow signatures)
  if (!selfTensorType && !expTensorType)
    return emitOpError(
        "at least one of 'self' or 'exponent' must be a ranked tensor");

  // 2. Any tensor operand must match the output tensor's exact shape
  if (selfTensorType && selfTensorType.getShape() != outType.getShape())
    return emitOpError("expected 'self' shape ")
           << selfTensorType.getShape() << " to match output shape "
           << outType.getShape();

  if (expTensorType && expTensorType.getShape() != outType.getShape())
    return emitOpError("expected 'exponent' shape ")
           << expTensorType.getShape() << " to match output shape "
           << outType.getShape();

  // 3. When output is an integer tensor:
  //    - Neither input can be a float (float inputs promote output to float in torch.pow)
  //    - Compile-time negative scalar integer exponents are disallowed
  if (isa<IntegerType>(outElemType)) {
    Type selfElemType = getElementTypeOrSelf(getSelf().getType());
    Type expElemType = getElementTypeOrSelf(getExponent().getType());

    if (isa<FloatType>(selfElemType))
      return emitOpError(
                 "cannot produce integer output when 'self' has float type (")
             << selfElemType << ")";

    if (isa<FloatType>(expElemType))
      return emitOpError("cannot produce integer output when 'exponent' has "
                         "float type (")
             << expElemType << ")";

    // Reject compile-time negative scalar integer exponents for integer outputs (matches R11)
    APInt expConstVal;
    if (!isa<RankedTensorType>(getExponent().getType()) &&
        matchPattern(getExponent(), m_ConstantInt(&expConstVal)) &&
        expConstVal.isNegative()) {
      return emitOpError(
          "integers to negative integer powers are not allowed");
    }
  }

  return success();
}
LogicalResult arithmetic::reduceminop::verify() {
  // Step 1: Downcasting to RankedTensorType unlocks tensor methods
  RankedTensorType inType = cast<RankedTensorType>(getInputTensor().getType());
  // Step 2: Get the rank from here
  int64_t rank = inType.getRank();

  SmallVector<bool> isReduced(rank, false);

  // Check if axis != None, and see if each provided axis is valid
  if (getAxis() != std::nullopt) {
    // Check if the axis lies in [-rank, rank)
    for (int64_t rawAxis : *getAxis()) {
      // Normalize negative axis (e.g. -1 -> rank - 1) so range becomes [0, rank)
      int64_t normAxis = rawAxis < 0 ? rawAxis + rank : rawAxis;

      if (normAxis < 0 || normAxis >= rank)
        return emitOpError("axis ")
               << rawAxis << " is out of bounds for rank " << rank;

      if (isReduced[normAxis])
        return emitOpError("duplicate reduction axis ") << normAxis;

      isReduced[normAxis] = true;
    }
  } else {
    // When axis is None (std::nullopt), reduce all dimensions
    std::fill(isReduced.begin(), isReduced.end(), true);
  }

  // Step 3: Build expected output shape and compare with getOut().getType()
  SmallVector<int64_t> expectedShape;
  bool keepdims = getKeepdims();

  // Expected output shape logic:
    // If isReduced[x] == true and keepdims == true: push 1 to expectedShape.
    // If isReduced[x] == true and keepdims == false: drop the dimension (do not append).
    // If isReduced[x] == false: keep the input dimension size (inType.getDimSize(x)).
  for (int64_t i = 0; i < rank; ++i) {
    if (isReduced[i]) {
      if (keepdims)
        expectedShape.push_back(1);
      // Otherwise (keepdims == false), ignore/drop this dimension
    } else {
      expectedShape.push_back(inType.getDimSize(i));
    }
  }

  RankedTensorType outType = cast<RankedTensorType>(getOut().getType());
  if (outType.getShape() != ArrayRef<int64_t>(expectedShape))
    return emitOpError("expected output shape ")
           << RankedTensorType::get(expectedShape, outType.getElementType())
           << ", but got " << outType;

  return success();
}

/*Canonilcazation using ReWrite Pattern
namespace{

// Canonicalize for arithmetic::addop
struct AddZero : public OpRewritePattern<arithmetic::addop> {
  using OpRewritePattern<arithmetic::addop>::OpRewritePattern;

  LogicalResult matchAndRewrite(arithmetic::addop op,
                                PatternRewriter &rewriter) const override {

    // Canonicalize x+0->x
    if (matchPattern(op.getVal2(), m_Zero()) ||
        matchPattern(op.getVal2(), m_AnyZeroFloat())) {
      rewriter.replaceOp(op, op.getVal1());
      return success();
    }

    // Canonicalize 0+x->x
    if (matchPattern(op.getVal1(), m_Zero()) ||
        matchPattern(op.getVal1(), m_AnyZeroFloat())) {
      rewriter.replaceOp(op, op.getVal2());
      return success();
    }

    return failure();
  }
};

struct AddSelf : public OpRewritePattern<arithmetic::addop> {
  using OpRewritePattern<arithmetic::addop>::OpRewritePattern;

  LogicalResult matchAndRewrite(arithmetic::addop op,
                                PatternRewriter &rewriter) const override {

    // Canonicalize x+x->x*2
    if (op.getVal1() == op.getVal2()){
      // Create constant 2 or 2.0 matching scalar or tensor type
      Location loc = op.getLoc();
      Type type = op.getType();
      Value two;

      // Check if scalar/tensor is a int; if float assigns to nullptr
      if (auto intType = dyn_cast<IntegerType>(getElementTypeOrSelf(type))) {
        auto attr = rewriter.getIntegerAttr(intType, 2);

        // IntTensor
        if (auto shapedType = dyn_cast<ShapedType>(type))
            two = arith::ConstantOp::create(
              rewriter, loc, DenseElementsAttr::get(shapedType, attr));

        // IntScalar
        else
            two = arith::ConstantOp::create(rewriter, loc, attr);
      }else if (auto floatType =
dyn_cast<FloatType>(getElementTypeOrSelf(type))) { auto attr =
rewriter.getFloatAttr(floatType, 2.0);

        // FloatTensor
        if (auto shapedType = dyn_cast<ShapedType>(type))
          two = arith::ConstantOp::create(
              rewriter, loc, DenseElementsAttr::get(shapedType, attr));
        // FloatScalar
        else
          two = arith::ConstantOp::create(rewriter, loc, attr);
        } else {
            return failure();
        }

        // Apply custom dialect mulop
        rewriter.replaceOpWithNewOp<arithmetic::mulop>(op, type, op.getVal1(),
two); return success();
    }

    return failure();
  }
};

// Canonicalize for arithmetic::mulop
struct MulZero : public OpRewritePattern<arithmetic::mulop> {
  using OpRewritePattern<arithmetic::mulop>::OpRewritePattern;

  LogicalResult matchAndRewrite(arithmetic::mulop op,
                                PatternRewriter &rewriter) const override {
    // Canonicalize x*0->0
    if (matchPattern(op.getVal2(), m_Zero()) ||
        matchPattern(op.getVal2(), m_AnyZeroFloat())) {
      rewriter.replaceOp(op, op.getVal2());
      return success();
    }

    // Canonicalize 0*x->0
    if (matchPattern(op.getVal1(), m_Zero()) ||
        matchPattern(op.getVal1(), m_AnyZeroFloat())) {
      rewriter.replaceOp(op, op.getVal1());
      return success();
    }

    return failure();
  }
};

struct MulOne : public OpRewritePattern<arithmetic::mulop> {
  using OpRewritePattern<arithmetic::mulop>::OpRewritePattern;

  LogicalResult matchAndRewrite(arithmetic::mulop op,
                                PatternRewriter &rewriter) const override {

    // Canonicalize x*1->x
    if (matchPattern(op.getVal2(), m_One()) ||
        matchPattern(op.getVal2(), m_OneFloat())) {
      rewriter.replaceOp(op, op.getVal1());
      return success();
    }

    // Canonicalize 1*x->x
    if (matchPattern(op.getVal1(), m_One()) ||
        matchPattern(op.getVal1(), m_OneFloat())) {
      rewriter.replaceOp(op, op.getVal2());
      return success();
    }

    return failure();
  }
};

}

void arithmetic::addop::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                       MLIRContext *context) {
    patterns.add<AddZero, AddSelf>(context);
}

void arithmetic::mulop::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                       MLIRContext *context) {
    patterns.add<MulZero, MulOne>(context);
}

*/

/* Canonilcazaion using ReWrite Pattern and Fold Method */

namespace {
struct AddSelf : public OpRewritePattern<arithmetic::addop> {
  using OpRewritePattern<arithmetic::addop>::OpRewritePattern;

  LogicalResult matchAndRewrite(arithmetic::addop op,
                                PatternRewriter &rewriter) const override {

    // Canonicalize x+x->x*2
    if (op.getVal1() == op.getVal2()) {
      // Create constant 2 or 2.0 matching scalar or tensor type
      Location loc = op.getLoc();
      Type type = op.getType();
      Value two;

      // Check if scalar/tensor is a int; if float assigns to nullptr
      if (auto intType = dyn_cast<IntegerType>(getElementTypeOrSelf(type))) {
        auto attr = rewriter.getIntegerAttr(intType, 2);

        // IntTensor
        if (auto shapedType = dyn_cast<ShapedType>(type))
          two = arith::ConstantOp::create(
              rewriter, loc, DenseElementsAttr::get(shapedType, attr));

        // IntScalar
        else
          two = arith::ConstantOp::create(rewriter, loc, attr);
      } else if (auto floatType =
                     dyn_cast<FloatType>(getElementTypeOrSelf(type))) {
        auto attr = rewriter.getFloatAttr(floatType, 2.0);

        // FloatTensor
        if (auto shapedType = dyn_cast<ShapedType>(type))
          two = arith::ConstantOp::create(
              rewriter, loc, DenseElementsAttr::get(shapedType, attr));
        // FloatScalar
        else
          two = arith::ConstantOp::create(rewriter, loc, attr);
      } else {
        return failure();
      }

      // Apply custom dialect mulop
      rewriter.replaceOpWithNewOp<arithmetic::mulop>(op, type, op.getVal1(),
                                                     two);
      return success();
    }

    return failure();
  }
};

// addcmulop: input + value * (tensor1 * tensor2)
struct Input_Zero : public OpRewritePattern<arithmetic::addcmulop> {
  using OpRewritePattern<arithmetic::addcmulop>::OpRewritePattern;

  LogicalResult matchAndRewrite(arithmetic::addcmulop op,
                                PatternRewriter &rewriter) const override {

    // Canonicalize 0 + value * (tensor1 * tensor2)->value * (tensor1 * tensor2)
    if (matchPattern(op.getInput(), m_Zero()) ||
        matchPattern(op.getInput(), m_AnyZeroFloat())) {

      // Map to arithmetic::mulop
      Location loc = op.getLoc();
      Type tensorType = op.getType();
      Value splatVal =
          tensor::SplatOp::create(rewriter, loc, tensorType, op.getValue());
      Value tensors_prod = arithmetic::mulop::create(
          rewriter, loc, tensorType, op.getTensor1(), op.getTensor2());
      rewriter.replaceOpWithNewOp<arithmetic::mulop>(op, tensorType, splatVal,
                                                     tensors_prod);
      return success();
    }

    return failure();
  }
};

struct Value_One : public OpRewritePattern<arithmetic::addcmulop> {
  using OpRewritePattern<arithmetic::addcmulop>::OpRewritePattern;

  LogicalResult matchAndRewrite(arithmetic::addcmulop op,
                                PatternRewriter &rewriter) const override {

    // Canonicalize input + 1 * (tensor1 * tensor2)->input + (tensor1 * tensor2)
    if (matchPattern(op.getValue(), m_One()) ||
        matchPattern(op.getValue(), m_OneFloat())) {

      // Map to arithmetic::mulop
      Location loc = op.getLoc();
      Type tensorType = op.getType();
      Value tensors_prod = arithmetic::mulop::create(
          rewriter, loc, tensorType, op.getTensor1(), op.getTensor2());
      rewriter.replaceOpWithNewOp<arithmetic::addop>(
          op, tensorType, op.getInput(), tensors_prod);
      return success();
    }

    return failure();
  }
};

struct Tensor1_One : public OpRewritePattern<arithmetic::addcmulop> {
  using OpRewritePattern<arithmetic::addcmulop>::OpRewritePattern;

  LogicalResult matchAndRewrite(arithmetic::addcmulop op,
                                PatternRewriter &rewriter) const override {

    // Canonicalize input + value * (dense<1> * tensor2)->input + (value *
    // tensor1)
    if (matchPattern(op.getTensor1(), m_One()) ||
        matchPattern(op.getTensor1(), m_OneFloat())) {

      // Map to arithmetic::mulop
      Location loc = op.getLoc();
      Type tensorType = op.getType();
      Value splatVal =
          tensor::SplatOp::create(rewriter, loc, tensorType, op.getValue());
      Value tensor2_value__prod = arithmetic::mulop::create(
          rewriter, loc, tensorType, splatVal, op.getTensor2());
      rewriter.replaceOpWithNewOp<arithmetic::addop>(
          op, tensorType, op.getInput(), tensor2_value__prod);
      return success();
    }

    return failure();
  }
};

struct Tensor2_One : public OpRewritePattern<arithmetic::addcmulop> {
  using OpRewritePattern<arithmetic::addcmulop>::OpRewritePattern;

  LogicalResult matchAndRewrite(arithmetic::addcmulop op,
                                PatternRewriter &rewriter) const override {

    // Canonicalize input + value * (tensor1 * dense<1>)->input + (value *
    // tensor1)
    if (matchPattern(op.getTensor2(), m_One()) ||
        matchPattern(op.getTensor2(), m_OneFloat())) {

      // Map to arithmetic::mulop
      Location loc = op.getLoc();
      Type tensorType = op.getType();
      Value splatVal =
          tensor::SplatOp::create(rewriter, loc, tensorType, op.getValue());
      Value tensor1_value__prod = arithmetic::mulop::create(
          rewriter, loc, tensorType, splatVal, op.getTensor1());
      rewriter.replaceOpWithNewOp<arithmetic::addop>(
          op, tensorType, op.getInput(), tensor1_value__prod);
      return success();
    }

    return failure();
  }
};
} // namespace

OpFoldResult arithmetic::addop::fold(FoldAdaptor adaptor) {

  // Canonicalize x+0->x
  if (matchPattern(adaptor.getVal2(), m_Zero()) ||
      matchPattern(adaptor.getVal2(), m_AnyZeroFloat())) {
    return getVal1();
  }

  // Canonicalize 0+x->x
  if (matchPattern(adaptor.getVal1(), m_Zero()) ||
      matchPattern(adaptor.getVal1(), m_AnyZeroFloat())) {
    return getVal2();
  }

  return {};
}

OpFoldResult arithmetic::mulop::fold(FoldAdaptor adaptor) {

  // Canonicalize x*0->0
  if (matchPattern(adaptor.getVal2(), m_Zero()) ||
      matchPattern(adaptor.getVal2(), m_AnyZeroFloat())) {
    return getVal2();
  }

  // Canonicalize 0*x->0
  if (matchPattern(adaptor.getVal1(), m_Zero()) ||
      matchPattern(adaptor.getVal1(), m_AnyZeroFloat())) {
    return getVal1();
  }

  // Canonicalize x*1->x
  if (matchPattern(adaptor.getVal2(), m_One()) ||
      matchPattern(adaptor.getVal2(), m_OneFloat())) {
    return getVal1();
  }

  // Canonicalize 1*x->x
  if (matchPattern(adaptor.getVal1(), m_One()) ||
      matchPattern(adaptor.getVal1(), m_OneFloat())) {
    return getVal2();
  }
  return {};
}

OpFoldResult arithmetic::addcmulop::fold(FoldAdaptor adaptor) {

  // input + value * (tensor1 * tensor2) ; here if value/tensor1/tensor2 is 0,
  // the entire mul can be skipped Canonicalize input + 0 * (tensor1 *
  // tensor2)->input
  if (matchPattern(adaptor.getValue(), m_Zero()) ||
      matchPattern(adaptor.getValue(), m_AnyZeroFloat())) {
    return getInput();
  }

  // Canonicalize input + value * (tensor1<0> * tensor2)->input
  if (matchPattern(adaptor.getTensor1(), m_Zero()) ||
      matchPattern(adaptor.getTensor1(), m_AnyZeroFloat())) {
    return getInput();
  }

  // Canonicalize input + value * (tensor1 * tensor2<0>)->input
  if (matchPattern(adaptor.getTensor2(), m_Zero()) ||
      matchPattern(adaptor.getTensor2(), m_AnyZeroFloat())) {
    return getInput();
  }
  return {};
}

OpFoldResult arithmetic::powerop::fold(FoldAdaptor adaptor) {
  // Canonicalize dense<1> ^ exponent -> dense<1>
  // Canonicalize self ^ 0 / self ^ dense<0> -> dense<1>
  RankedTensorType outType = dyn_cast<RankedTensorType>(getOut().getType());
  if (!outType)
    return {};

  bool isOneBase = matchPattern(adaptor.getSelf(), m_One()) ||
                   matchPattern(adaptor.getSelf(), m_OneFloat());
  bool isZeroExp = matchPattern(adaptor.getExponent(), m_Zero()) ||
                   matchPattern(adaptor.getExponent(), m_AnyZeroFloat());

  if (isOneBase || isZeroExp) {
    Type outElemType = outType.getElementType();
    if (IntegerType intType = dyn_cast<IntegerType>(outElemType)) {
      IntegerAttr oneAttr = IntegerAttr::get(intType, 1);
      return DenseElementsAttr::get(outType, oneAttr);
    }
    if (FloatType floatType = dyn_cast<FloatType>(outElemType)) {
      FloatAttr oneAttr = FloatAttr::get(floatType, 1.0);
      return DenseElementsAttr::get(outType, oneAttr);
    }
  }

  return {};
}
void arithmetic::addop::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                                    MLIRContext *context) {
  patterns.add<AddSelf>(context);
}
void arithmetic::addcmulop::getCanonicalizationPatterns(
    RewritePatternSet &patterns, MLIRContext *context) {
  patterns.add<Input_Zero, Value_One, Tensor1_One, Tensor2_One>(context);
}