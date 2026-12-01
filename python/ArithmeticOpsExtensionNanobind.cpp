#include "arithmeticops-c/Dialects.h"
#include "mlir-c/IR.h"
#include "mlir/Bindings/Python/Nanobind.h"
#include "mlir/Bindings/Python/NanobindAdaptors.h"

namespace nb = nanobind;
using namespace mlir::python::nanobind_adaptors;

NB_MODULE(_arithmeticopsDialects, m) {
  auto arithmeticopsM = m.def_submodule("arithmeticops");

  arithmeticopsM.def(
      "register_dialect",
      [](MlirContext context, bool load) {
        MlirDialectHandle handle = mlirGetDialectHandle__arithmeticops__();
        mlirDialectHandleRegisterDialect(handle, context);
        if (load) {
          mlirDialectHandleLoadDialect(handle, context);
        }
      },
      nb::arg("context") = nb::none(), nb::arg("load") = true);

  arithmeticopsM.def("register_passes",
                     []() { mlirRegisterArithmeticOpsPasses(); });
}