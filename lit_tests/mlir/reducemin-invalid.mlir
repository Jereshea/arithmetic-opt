// RUN: arithmetic-opt %s --split-input-file --verify-diagnostics

func.func @invalid_axis_oob(%arg0: tensor<2x3xf32>) -> tensor<2xf32> {
  // expected-error @below {{axis 5 is out of bounds for rank 2}}
  %0 = "arithmeticops.reduce_min"(%arg0) {axis = array<i64: 5>, keepdims = false} : (tensor<2x3xf32>) -> tensor<2xf32>
  return %0 : tensor<2xf32>
}

// -----

func.func @invalid_out_shape_keepdims(%arg0: tensor<2x3xf32>) -> tensor<2x3xf32> {
  // expected-error @below {{expected output shape 'tensor<2x1xf32>', but got 'tensor<2x3xf32>'}}
  %0 = "arithmeticops.reduce_min"(%arg0) {axis = array<i64: 1>, keepdims = true} : (tensor<2x3xf32>) -> tensor<2x3xf32>
  return %0 : tensor<2x3xf32>
}