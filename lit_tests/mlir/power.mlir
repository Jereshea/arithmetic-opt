// RUN: arithmetic-opt %s --convert-arithmeticops-to-standard -split-input-file -verify-diagnostics | FileCheck %s

// Case A: Float output -> lowers to math.powf

// Case A(i) + A(ii): Tensor base (i32) + Tensor exponent (f32) -> sitofp on self + math.powf
// CHECK-LABEL: func.func @test_power_tensor_i32_tensor_f32_to_f32
// CHECK-SAME: (%[[SELF:.*]]: tensor<4xi32>, %[[EXP:.*]]: tensor<4xf32>)
func.func @test_power_tensor_i32_tensor_f32_to_f32(%self: tensor<4xi32>, %exp: tensor<4xf32>) -> tensor<4xf32> {
  // CHECK: %[[CAST:.*]] = arith.sitofp %[[SELF]] : tensor<4xi32> to tensor<4xf32>
  // CHECK: %[[RES:.*]] = math.powf %[[CAST]], %[[EXP]] : tensor<4xf32>
  // CHECK: return %[[RES]] : tensor<4xf32>
  %0 = "arithmeticops.power"(%self, %exp) : (tensor<4xi32>, tensor<4xf32>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}

// Case A(i) + A(iii): Tensor base (i64) + Scalar integer exponent (i32) -> sitofp both + splat exp + math.powf
// CHECK-LABEL: func.func @test_power_tensor_i64_scalar_i32_to_f32
// CHECK-SAME: (%[[SELF:.*]]: tensor<4xi64>, %[[EXP:.*]]: i32)
func.func @test_power_tensor_i64_scalar_i32_to_f32(%self: tensor<4xi64>, %exp: i32) -> tensor<4xf32> {
  // CHECK: %[[SELF_F32:.*]] = arith.sitofp %[[SELF]] : tensor<4xi64> to tensor<4xf32>
  // CHECK: %[[EXP_F32:.*]] = arith.sitofp %[[EXP]] : i32 to f32
  // CHECK: %[[SPLAT:.*]] = tensor.splat %[[EXP_F32]] : tensor<4xf32>
  // CHECK: %[[RES:.*]] = math.powf %[[SELF_F32]], %[[SPLAT]] : tensor<4xf32>
  // CHECK: return %[[RES]] : tensor<4xf32>
  %0 = "arithmeticops.power"(%self, %exp) : (tensor<4xi64>, i32) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}

// Case A(ii) with promotion: Tensor base (f32) + Integer tensor exponent (i32) -> sitofp on exp tensor
// CHECK-LABEL: func.func @test_power_tensor_f32_tensor_i32_to_f32
// CHECK-SAME: (%[[SELF:.*]]: tensor<4xf32>, %[[EXP:.*]]: tensor<4xi32>)
func.func @test_power_tensor_f32_tensor_i32_to_f32(%self: tensor<4xf32>, %exp: tensor<4xi32>) -> tensor<4xf32> {
  // CHECK: %[[EXP_F32:.*]] = arith.sitofp %[[EXP]] : tensor<4xi32> to tensor<4xf32>
  // CHECK: %[[RES:.*]] = math.powf %[[SELF]], %[[EXP_F32]] : tensor<4xf32>
  // CHECK: return %[[RES]] : tensor<4xf32>
  %0 = "arithmeticops.power"(%self, %exp) : (tensor<4xf32>, tensor<4xi32>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}

// Case A(iv) Sub-case 1: Tensor base (f32) + Scalar exponent (f32 == f32) -> direct splat + math.powf
// CHECK-LABEL: func.func @test_power_tensor_f32_scalar_f32
// CHECK-SAME: (%[[SELF:.*]]: tensor<4xf32>, %[[EXP:.*]]: f32)
func.func @test_power_tensor_f32_scalar_f32(%self: tensor<4xf32>, %exp: f32) -> tensor<4xf32> {
  // CHECK: %[[SPLAT:.*]] = tensor.splat %[[EXP]] : tensor<4xf32>
  // CHECK: %[[RES:.*]] = math.powf %[[SELF]], %[[SPLAT]] : tensor<4xf32>
  // CHECK: return %[[RES]] : tensor<4xf32>
  %0 = "arithmeticops.power"(%self, %exp) : (tensor<4xf32>, f32) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}

// Case A(iv) Sub-case 2: narrower float (f16 -> f32) -> arith.extf + splat
// CHECK-LABEL: func.func @test_power_f16_to_f32
// CHECK-SAME: (%[[SELF:.*]]: tensor<4xf16>, %[[EXP:.*]]: f16)
func.func @test_power_f16_to_f32(%self: tensor<4xf16>, %exp: f16) -> tensor<4xf32> {
  // CHECK: %[[SELF_EXT:.*]] = arith.extf %[[SELF]] : tensor<4xf16> to tensor<4xf32>
  // CHECK: %[[EXP_EXT:.*]] = arith.extf %[[EXP]] : f16 to f32
  // CHECK: %[[SPLAT:.*]] = tensor.splat %[[EXP_EXT]] : tensor<4xf32>
  // CHECK: %[[RES:.*]] = math.powf %[[SELF_EXT]], %[[SPLAT]] : tensor<4xf32>
  // CHECK: return %[[RES]] : tensor<4xf32>
  %0 = "arithmeticops.power"(%self, %exp) : (tensor<4xf16>, f16) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}

// Case A(iv) Sub-case 3: wider float (f64 -> f32) -> arith.truncf + splat
// CHECK-LABEL: func.func @test_power_f64_to_f32
// CHECK-SAME: (%[[SELF:.*]]: tensor<4xf64>, %[[EXP:.*]]: f64)
func.func @test_power_f64_to_f32(%self: tensor<4xf64>, %exp: f64) -> tensor<4xf32> {
  // CHECK: %[[SELF_TRUNC:.*]] = arith.truncf %[[SELF]] : tensor<4xf64> to tensor<4xf32>
  // CHECK: %[[EXP_TRUNC:.*]] = arith.truncf %[[EXP]] : f64 to f32
  // CHECK: %[[SPLAT:.*]] = tensor.splat %[[EXP_TRUNC]] : tensor<4xf32>
  // CHECK: %[[RES:.*]] = math.powf %[[SELF_TRUNC]], %[[SPLAT]] : tensor<4xf32>
  // CHECK: return %[[RES]] : tensor<4xf32>
  %0 = "arithmeticops.power"(%self, %exp) : (tensor<4xf64>, f64) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}

// Case A(iv) Sub-case 4: same bit-width different float (bf16 -> f16 via f32)
// CHECK-LABEL: func.func @test_power_bf16_to_f16
// CHECK-SAME: (%[[SELF:.*]]: tensor<4xbf16>, %[[EXP:.*]]: bf16)
func.func @test_power_bf16_to_f16(%self: tensor<4xbf16>, %exp: bf16) -> tensor<4xf16> {
  // CHECK: %[[SELF_F32:.*]] = arith.extf %[[SELF]] : tensor<4xbf16> to tensor<4xf32>
  // CHECK: %[[SELF_F16:.*]] = arith.truncf %[[SELF_F32]] : tensor<4xf32> to tensor<4xf16>
  // CHECK: %[[EXP_F32:.*]] = arith.extf %[[EXP]] : bf16 to f32
  // CHECK: %[[EXP_F16:.*]] = arith.truncf %[[EXP_F32]] : f32 to f16
  // CHECK: %[[SPLAT:.*]] = tensor.splat %[[EXP_F16]] : tensor<4xf16>
  // CHECK: %[[RES:.*]] = math.powf %[[SELF_F16]], %[[SPLAT]] : tensor<4xf16>
  // CHECK: return %[[RES]] : tensor<4xf16>
  %0 = "arithmeticops.power"(%self, %exp) : (tensor<4xbf16>, bf16) -> tensor<4xf16>
  return %0 : tensor<4xf16>
}

// Case B: Integer output -> lowers to math.ipowi

// Case B(ii): Tensor base (i32) + Tensor exponent (i32) -> direct math.ipowi
// CHECK-LABEL: func.func @test_power_tensor_i32_tensor_i32
// CHECK-SAME: (%[[SELF:.*]]: tensor<4xi32>, %[[EXP:.*]]: tensor<4xi32>)
func.func @test_power_tensor_i32_tensor_i32(%self: tensor<4xi32>, %exp: tensor<4xi32>) -> tensor<4xi32> {
  // CHECK: %[[RES:.*]] = math.ipowi %[[SELF]], %[[EXP]] : tensor<4xi32>
  // CHECK: return %[[RES]] : tensor<4xi32>
  %0 = "arithmeticops.power"(%self, %exp) : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi32>
  return %0 : tensor<4xi32>
}

// Case B(ii) with width extension: Tensor base (i32) + narrower integer tensor exponent (i16) -> extsi on exp tensor
// CHECK-LABEL: func.func @test_power_tensor_i32_tensor_i16_to_i32
// CHECK-SAME: (%[[SELF:.*]]: tensor<4xi32>, %[[EXP:.*]]: tensor<4xi16>)
func.func @test_power_tensor_i32_tensor_i16_to_i32(%self: tensor<4xi32>, %exp: tensor<4xi16>) -> tensor<4xi32> {
  // CHECK: %[[EXP_EXT:.*]] = arith.extsi %[[EXP]] : tensor<4xi16> to tensor<4xi32>
  // CHECK: %[[RES:.*]] = math.ipowi %[[SELF]], %[[EXP_EXT]] : tensor<4xi32>
  // CHECK: return %[[RES]] : tensor<4xi32>
  %0 = "arithmeticops.power"(%self, %exp) : (tensor<4xi32>, tensor<4xi16>) -> tensor<4xi32>
  return %0 : tensor<4xi32>
}

// Case B(iv) Sub-case 1: Tensor base (i32) + Scalar exponent (i32 == i32) -> direct splat + math.ipowi
// CHECK-LABEL: func.func @test_power_tensor_i32_scalar_i32
// CHECK-SAME: (%[[SELF:.*]]: tensor<4xi32>, %[[EXP:.*]]: i32)
func.func @test_power_tensor_i32_scalar_i32(%self: tensor<4xi32>, %exp: i32) -> tensor<4xi32> {
  // CHECK: %[[SPLAT:.*]] = tensor.splat %[[EXP]] : tensor<4xi32>
  // CHECK: %[[RES:.*]] = math.ipowi %[[SELF]], %[[SPLAT]] : tensor<4xi32>
  // CHECK: return %[[RES]] : tensor<4xi32>
  %0 = "arithmeticops.power"(%self, %exp) : (tensor<4xi32>, i32) -> tensor<4xi32>
  return %0 : tensor<4xi32>
}

// Case B(iv) Sub-case 2: narrower int (i16 -> i32) -> arith.extsi + splat
// CHECK-LABEL: func.func @test_power_i16_to_i32
// CHECK-SAME: (%[[SELF:.*]]: tensor<4xi16>, %[[EXP:.*]]: i16)
func.func @test_power_i16_to_i32(%self: tensor<4xi16>, %exp: i16) -> tensor<4xi32> {
  // CHECK: %[[SELF_EXT:.*]] = arith.extsi %[[SELF]] : tensor<4xi16> to tensor<4xi32>
  // CHECK: %[[EXP_EXT:.*]] = arith.extsi %[[EXP]] : i16 to i32
  // CHECK: %[[SPLAT:.*]] = tensor.splat %[[EXP_EXT]] : tensor<4xi32>
  // CHECK: %[[RES:.*]] = math.ipowi %[[SELF_EXT]], %[[SPLAT]] : tensor<4xi32>
  // CHECK: return %[[RES]] : tensor<4xi32>
  %0 = "arithmeticops.power"(%self, %exp) : (tensor<4xi16>, i16) -> tensor<4xi32>
  return %0 : tensor<4xi32>
}

// Case B(iv) Sub-case 3: wider int (i64 -> i32) -> arith.trunci + splat
// CHECK-LABEL: func.func @test_power_i64_to_i32
// CHECK-SAME: (%[[SELF:.*]]: tensor<4xi64>, %[[EXP:.*]]: i64)
func.func @test_power_i64_to_i32(%self: tensor<4xi64>, %exp: i64) -> tensor<4xi32> {
  // CHECK: %[[SELF_TRUNC:.*]] = arith.trunci %[[SELF]] : tensor<4xi64> to tensor<4xi32>
  // CHECK: %[[EXP_TRUNC:.*]] = arith.trunci %[[EXP]] : i64 to i32
  // CHECK: %[[SPLAT:.*]] = tensor.splat %[[EXP_TRUNC]] : tensor<4xi32>
  // CHECK: %[[RES:.*]] = math.ipowi %[[SELF_TRUNC]], %[[SPLAT]] : tensor<4xi32>
  // CHECK: return %[[RES]] : tensor<4xi32>
  %0 = "arithmeticops.power"(%self, %exp) : (tensor<4xi64>, i64) -> tensor<4xi32>
  return %0 : tensor<4xi32>
}

// Case B(v): Negative dense tensor integer exponent with integer output -> allowed (matches torch.pow A15)
// CHECK-LABEL: func.func @test_power_neg_tensor_exp
// CHECK-SAME: (%[[SELF:.*]]: tensor<4xi32>)
func.func @test_power_neg_tensor_exp(%self: tensor<4xi32>) -> tensor<4xi32> {
  // CHECK: %[[EXP:.*]] = arith.constant dense<[1, -2, 3, 4]> : tensor<4xi32>
  // CHECK: %[[RES:.*]] = math.ipowi %[[SELF]], %[[EXP]] : tensor<4xi32>
  // CHECK: return %[[RES]] : tensor<4xi32>
  %exp = arith.constant dense<[1, -2, 3, 4]> : tensor<4xi32>
  %0 = "arithmeticops.power"(%self, %exp) : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi32>
  return %0 : tensor<4xi32>
}
// -----

// Invalid float base with integer output -> rejected by verifier
func.func @test_power_invalid_float_base_to_int(%self: tensor<4xf32>, %exp: i32) -> tensor<4xi32> {
  // expected-error@+1 {{'arithmeticops.power' op cannot produce integer output when 'self' has float type ('f32')}}
  %0 = "arithmeticops.power"(%self, %exp) : (tensor<4xf32>, i32) -> tensor<4xi32>
  return %0 : tensor<4xi32>
}

// -----

// Invalid float exponent with integer output -> rejected by verifier
func.func @test_power_invalid_float_exp_to_int(%self: tensor<4xi32>, %exp: f32) -> tensor<4xi32> {
  // expected-error@+1 {{'arithmeticops.power' op cannot produce integer output when 'exponent' has float type ('f32')}}
  %0 = "arithmeticops.power"(%self, %exp) : (tensor<4xi32>, f32) -> tensor<4xi32>
  return %0 : tensor<4xi32>
}

// -----

// Invalid shape mismatch between self and tensor exponent -> rejected by verifier
func.func @test_power_invalid_shape_mismatch(%self: tensor<4xf32>, %exp: tensor<2xf32>) -> tensor<4xf32> {
  // expected-error@+1 {{'arithmeticops.power' op expected 'exponent' shape 2 to match output shape 4}}
  %0 = "arithmeticops.power"(%self, %exp) : (tensor<4xf32>, tensor<2xf32>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}

// -----

// Invalid negative scalar integer exponent with integer output -> rejected by verifier
func.func @test_power_invalid_neg_scalar_exp(%self: tensor<4xi32>) -> tensor<4xi32> {
  %exp = arith.constant -2 : i32
  // expected-error@+1 {{'arithmeticops.power' op integers to negative integer powers are not allowed}}
  %0 = "arithmeticops.power"(%self, %exp) : (tensor<4xi32>, i32) -> tensor<4xi32>
  return %0 : tensor<4xi32>
}

// -----

// Invalid both scalar operands -> rejected by verifier (matches torch.pow R1/R2)
func.func @test_power_invalid_both_scalars(%self: i32, %exp: i32) -> tensor<4xi32> {
  // expected-error@+1 {{'arithmeticops.power' op at least one of 'self' or 'exponent' must be a ranked tensor}}
  %0 = "arithmeticops.power"(%self, %exp) : (i32, i32) -> tensor<4xi32>
  return %0 : tensor<4xi32>
}

// -----

// Invalid shape mismatch on 'self' -> rejected by verifier (matches torch.pow R3)
func.func @test_power_invalid_self_shape_mismatch(%self: tensor<2xf32>, %exp: tensor<4xf32>) -> tensor<4xf32> {
  // expected-error@+1 {{'arithmeticops.power' op expected 'self' shape 2 to match output shape 4}}
  %0 = "arithmeticops.power"(%self, %exp) : (tensor<2xf32>, tensor<4xf32>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}