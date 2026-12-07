#ifndef ARITHMETICOPS_ARITHMETICOPSLOWERING_H
#define ARITHMETICOPS_ARITHMETICOPSLOWERING_H

#include "mlir/IR/PatternMatch.h"

namespace arithmetic {

/// Populates patterns to lower `arithmeticops` operations to the standard dialects.
void populateArithmeticOpsToStandardConversionPatterns(
    mlir::RewritePatternSet &patterns);

} // namespace arithmetic

#endif