// RUN: arithmetic-opt %s --canonicalize | FileCheck %s

// Case 1: dense<1> ^ exponent (scalar) -> dense<1.0> (with int -> float promotion)
// CHECK-LABEL: func.func @test_power_one_base_i32_scalar_exp_to_f32
// CHECK-SAME: (%[[EXP:.*]]: f32)
func.func @test_power_one_base_i32_scalar_exp_to_f32(%exp: f32) -> tensor<4xf32> {
  // CHECK: %[[CST:.*]] = arith.constant dense<1.000000e+00> : tensor<4xf32>
  // CHECK-NOT: arithmeticops.power
  // CHECK: return %[[CST]] : tensor<4xf32>
  %c1 = arith.constant dense<1> : tensor<4xi32>
  %0 = "arithmeticops.power"(%c1, %exp) : (tensor<4xi32>, f32) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}

// Case 2: dense<1.0> ^ exponent (tensor) -> dense<1.0>
// CHECK-LABEL: func.func @test_power_one_base_f32_tensor_exp
// CHECK-SAME: (%[[EXP:.*]]: tensor<2x3xf32>)
func.func @test_power_one_base_f32_tensor_exp(%exp: tensor<2x3xf32>) -> tensor<2x3xf32> {
  // CHECK: %[[CST:.*]] = arith.constant dense<1.000000e+00> : tensor<2x3xf32>
  // CHECK-NOT: arithmeticops.power
  // CHECK: return %[[CST]] : tensor<2x3xf32>
  %c1 = arith.constant dense<1.0> : tensor<2x3xf32>
  %0 = "arithmeticops.power"(%c1, %exp) : (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  return %0 : tensor<2x3xf32>
}

// Case 3: self ^ dense<0> -> dense<1> (tensor exponent, integer output)
// CHECK-LABEL: func.func @test_power_tensor_zero_exp_i32
// CHECK-SAME: (%[[SELF:.*]]: tensor<4xi32>)
func.func @test_power_tensor_zero_exp_i32(%self: tensor<4xi32>) -> tensor<4xi32> {
  // CHECK: %[[CST:.*]] = arith.constant dense<1> : tensor<4xi32>
  // CHECK-NOT: arithmeticops.power
  // CHECK: return %[[CST]] : tensor<4xi32>
  %c0 = arith.constant dense<0> : tensor<4xi32>
  %0 = "arithmeticops.power"(%self, %c0) : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi32>
  return %0 : tensor<4xi32>
}

// Case 4: self ^ 0.0 -> dense<1.0> (scalar zero exponent, float output)
// CHECK-LABEL: func.func @test_power_scalar_zero_exp_f32
// CHECK-SAME: (%[[SELF:.*]]: tensor<4xf32>)
func.func @test_power_scalar_zero_exp_f32(%self: tensor<4xf32>) -> tensor<4xf32> {
  // CHECK: %[[CST:.*]] = arith.constant dense<1.000000e+00> : tensor<4xf32>
  // CHECK-NOT: arithmeticops.power
  // CHECK: return %[[CST]] : tensor<4xf32>
  %c0 = arith.constant 0.0 : f32
  %0 = "arithmeticops.power"(%self, %c0) : (tensor<4xf32>, f32) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}