#include "arithmeticops/arithmetic.h"
#include "arithmeticops/arithmeticop.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Math/IR/Math.h"

using namespace mlir;
using namespace arithmetic;

#include "arithmeticops/arithmeticopsDialect.cpp.inc"

void arithmeticops::initialize() {
  addOperations<
#define GET_OP_LIST
#include "arithmeticops/arithmeticops.cpp.inc"
      >();
}

Operation *arithmeticops::materializeConstant(OpBuilder &builder,
                                              Attribute value, Type type,
                                              Location loc) {
  if (TypedAttr typedAttr = dyn_cast<TypedAttr>(value))
    if (arith::ConstantOp::isBuildableWith(typedAttr, type))
      return arith::ConstantOp::create(builder, loc, type, typedAttr);
  return nullptr;
}