#include "arithmeticops-c/Dialects.h"
#include "arithmeticops/Passes.h"
#include "arithmeticops/arithmetic.h"
#include "mlir/CAPI/Registration.h"

MLIR_DEFINE_CAPI_DIALECT_REGISTRATION(arithmeticops, arithmeticops,
                                      ::arithmetic::arithmeticops)

void mlirRegisterArithmeticOpsPasses(void) {
  ::arithmetic::registerArithmeticOpsPasses();
}