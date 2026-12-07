add_mlir_dialect_library(MLIRArithmeticOps
        arithmetic.cpp
        arithmeticop.cpp
        ArithmeticOpsLowering.cpp
        ArithmeticOpsFusion.cpp
        Passes.cpp

        ADDITIONAL_HEADER_DIRS
        ${PROJECT_SOURCE_DIR}/include/arithmeticops

        DEPENDS
        MLIRarithmeticopsIncGen
        MLIRArithmeticOpsPassesIncGen

        LINK_LIBS PUBLIC
        MLIRIR
        MLIRInferTypeOpInterface
        MLIRFuncDialect
        MLIRTransforms
        MLIRArithDialect
        MLIRTensorDialect
        MLIRMathDialect
        )
