add_mlir_public_c_api_library(MLIRArithmeticOpsCAPI
  Dialects.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/arithmeticops-c

  LINK_LIBS PUBLIC
  MLIRCAPIIR
  MLIRCAPITransforms
  MLIRArithmeticOps
)
