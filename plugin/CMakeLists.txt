add_llvm_library(ArithmeticOpsPlugin MODULE
  ArithmeticOpsPlugin.cpp
  $<TARGET_OBJECTS:obj.MLIRArithmeticOps>
  PARTIAL_SOURCES_INTENDED
)
add_dependencies(ArithmeticOpsPlugin
  MLIRarithmeticopsIncGen
  MLIRArithmeticOpsPassesIncGen
)