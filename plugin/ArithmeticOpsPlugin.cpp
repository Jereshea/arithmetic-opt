// plugin/ArithmeticOpsPlugin.cpp
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Tools/Plugins/DialectPlugin.h"
#include "mlir/Tools/Plugins/PassPlugin.h"

#include "arithmeticops/arithmetic.h"
#include "arithmeticops/Passes.h"

using namespace mlir;

/// Register the arithmeticops dialect when loaded via --load-dialect-plugin
extern "C" LLVM_ATTRIBUTE_WEAK ::mlir::DialectPluginLibraryInfo
mlirGetDialectPluginInfo() {
  return {MLIR_PLUGIN_API_VERSION, "ArithmeticOps", LLVM_VERSION_STRING,
          [](DialectRegistry *registry) {
            registry->insert<::arithmetic::arithmeticops>();
          }};
}

/// Register ArithmeticOps passes when loaded via --load-pass-plugin
extern "C" LLVM_ATTRIBUTE_WEAK ::mlir::PassPluginLibraryInfo
mlirGetPassPluginInfo() {
  return {MLIR_PLUGIN_API_VERSION, "ArithmeticOpsPasses", LLVM_VERSION_STRING,
          []() {
            ::arithmetic::registerArithmeticOpsPasses();
          }};
}