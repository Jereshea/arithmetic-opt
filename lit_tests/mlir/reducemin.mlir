// RUN: arithmetic-opt %s --convert-arithmeticops-to-standard | FileCheck %s

// CHECK-LABEL: func.func @reduce_min_f32_axis1
func.func @reduce_min_f32_axis1(%arg0: tensor<2x3xf32>) -> tensor<2xf32> {
  // CHECK-DAG: %[[INF:.*]] = arith.constant 0x7F800000 : f32
  // CHECK-DAG: %[[EMPTY:.*]] = tensor.empty() : tensor<2xf32>
  // CHECK:     %[[FILL:.*]] = linalg.fill ins(%[[INF]] : f32) outs(%[[EMPTY]] : tensor<2xf32>) -> tensor<2xf32>
  // CHECK:     %[[RED:.*]] = linalg.reduce ins(%arg0 : tensor<2x3xf32>) outs(%[[FILL]] : tensor<2xf32>) dimensions = [1]
  // CHECK-NEXT:  (%[[IN:.*]]: f32, %[[INIT:.*]]: f32) {
  // CHECK:         %[[MIN:.*]] = arith.minimumf %[[IN]], %[[INIT]] : f32
  // CHECK:         linalg.yield %[[MIN]] : f32
  // CHECK:     return %[[RED]] : tensor<2xf32>
  %0 = "arithmeticops.reduce_min"(%arg0) {axis = array<i64: 1>, keepdims = false} : (tensor<2x3xf32>) -> tensor<2xf32>
  return %0 : tensor<2xf32>
}

// CHECK-LABEL: func.func @reduce_min_i32_keepdims_axis0
func.func @reduce_min_i32_keepdims_axis0(%arg0: tensor<2x3xi32>) -> tensor<1x3xi32> {
  // CHECK-DAG: %[[MAXI:.*]] = arith.constant 2147483647 : i32
  // CHECK-DAG: %[[EMPTY:.*]] = tensor.empty() : tensor<3xi32>
  // CHECK:     %[[FILL:.*]] = linalg.fill ins(%[[MAXI]] : i32) outs(%[[EMPTY]] : tensor<3xi32>) -> tensor<3xi32>
  // CHECK:     %[[RED:.*]] = linalg.reduce ins(%arg0 : tensor<2x3xi32>) outs(%[[FILL]] : tensor<3xi32>) dimensions = [0]
  // CHECK-NEXT:  (%[[IN:.*]]: i32, %[[INIT:.*]]: i32) {
  // CHECK:         %[[MIN:.*]] = arith.minsi %[[IN]], %[[INIT]] : i32
  // CHECK:         linalg.yield %[[MIN]] : i32
  // CHECK:     %[[EXP:.*]] = tensor.expand_shape %[[RED]] {{\[\[0, 1\]\]}} output_shape [1, 3] : tensor<3xi32> into tensor<1x3xi32>
  // CHECK:     return %[[EXP]] : tensor<1x3xi32>
  %0 = "arithmeticops.reduce_min"(%arg0) {axis = array<i64: 0>, keepdims = true} : (tensor<2x3xi32>) -> tensor<1x3xi32>
  return %0 : tensor<1x3xi32>
}