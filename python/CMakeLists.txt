include(AddMLIRPython)

add_compile_definitions("MLIR_PYTHON_PACKAGE_PREFIX=mlir_arithmeticops.")
set(MLIR_BINDINGS_PYTHON_NB_DOMAIN "mlir_arithmeticops")

declare_mlir_python_sources(ArithmeticOpsPythonSources)

declare_mlir_dialect_python_bindings(
  ADD_TO_PARENT ArithmeticOpsPythonSources
  ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/mlir_arithmeticops"
  TD_FILE dialects/ArithmeticOpsBinding.td
  SOURCES
    dialects/arithmeticops.py
  DIALECT_NAME arithmeticops
)

declare_mlir_python_extension(ArithmeticOpsPythonSources.NanobindExtension
  MODULE_NAME _arithmeticopsDialects
  ADD_TO_PARENT ArithmeticOpsPythonSources
  SOURCES
    ArithmeticOpsExtensionNanobind.cpp
  PRIVATE_LINK_LIBS
    LLVMSupport
  EMBED_CAPI_LINK_LIBS
    MLIRArithmeticOpsCAPI
)

set(ARITHMETICOPS_PYTHON_SOURCES
  MLIRPythonSources.Core
  MLIRPythonExtension.RegisterEverything
  MLIRPythonSources.Dialects.builtin
  MLIRPythonSources.Dialects.func
  MLIRPythonSources.Dialects.arith
  MLIRPythonSources.Dialects.transform
  MLIRPythonSources.Dialects.llvm
  ArithmeticOpsPythonSources
  MLIRPythonSources.ExecutionEngine
)

add_mlir_python_common_capi_library(ArithmeticOpsPythonCAPI
  INSTALL_COMPONENT ArithmeticOpsPythonModules
  INSTALL_DESTINATION python_packages/arithmeticops/mlir_arithmeticops/_mlir_libs
  OUTPUT_DIRECTORY "${MLIR_BINARY_DIR}/python_packages/arithmeticops/mlir_arithmeticops/_mlir_libs"
  RELATIVE_INSTALL_ROOT "../../../.."
  DECLARED_SOURCES ${ARITHMETICOPS_PYTHON_SOURCES}
)

target_sources(ArithmeticOpsPythonCAPI PRIVATE
  $<TARGET_OBJECTS:obj.MLIRCAPITransforms>
  $<TARGET_OBJECTS:obj.MLIRCAPIRegisterEverything>
)
target_link_libraries(ArithmeticOpsPythonCAPI PRIVATE
  MLIRTransforms
  MLIRRegisterAllDialects
  MLIRRegisterAllPasses
  MLIRRegisterAllExtensions
)

add_mlir_python_modules(ArithmeticOpsPythonModules
  ROOT_PREFIX "${MLIR_BINARY_DIR}/python_packages/arithmeticops/mlir_arithmeticops"
  INSTALL_PREFIX "python_packages/arithmeticops/mlir_arithmeticops"
  DECLARED_SOURCES ${ARITHMETICOPS_PYTHON_SOURCES}
  COMMON_CAPI_LINK_LIBS
    ArithmeticOpsPythonCAPI
)
