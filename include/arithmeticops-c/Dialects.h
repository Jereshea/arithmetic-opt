#ifndef ARITHMETICOPS_C_DIALECTS_H
#define ARITHMETICOPS_C_DIALECTS_H

#include "mlir-c/IR.h"

#ifdef __cplusplus
extern "C" {
#endif

MLIR_DECLARE_CAPI_DIALECT_REGISTRATION(ArithmeticOps, arithmeticops);
MLIR_CAPI_EXPORTED void mlirRegisterArithmeticOpsPasses(void);

#ifdef __cplusplus
}
#endif

#endif 
