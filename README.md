# arithmetic-opt (`arithmeticops` MLIR Sample Dialect & Example Repo)
> **Source Repository:** [github.com/Jereshea/arithmetic-opt](https://github.com/Jereshea/arithmetic-opt)

An end-to-end **MLIR example repository** and custom out-of-tree **MLIR sample dialect** (`arithmeticops`) with a standalone optimizer driver (`arithmetic-opt`). Built from scratch to explore modern MLIR compiler development, it demonstrates:

- **MLIR Operation Definition Specification (ODS) & Custom Verifiers:** Custom TableGen dialect (`hasConstantMaterializer = 1`) and operation definitions (`add`, `mul`, `addcmul`, `fusedaddmul`, polymorphic `power`, and axis-based `reduce_min` supporting `keepdims` and custom C++ `verify()` diagnostics).
- **Operator Fusion Pass (`--fuse-arithmetic-ops`):** Pattern-based graph fusion combining `arithmeticops.mul` + `arithmeticops.add` into a single `arithmeticops.fusedaddmul` operation.
- **Folding & Canonicalization (`--canonicalize`):** Hybrid in-place constant/identity folding (`hasFolder = 1` + dialect `materializeConstant`) and structural `OpRewritePattern` canonicalization (`hasCanonicalizer = 1`).
- **Progressive Dialect Lowering (`--convert-arithmeticops-to-standard`):** Dialect conversion to standard `arith`, `math`, `tensor`, and `linalg` dialects (including integer/float type promotion, bit-width extension/truncation, scalar splatting, and `linalg.reduce` + `tensor.expand_shape` lowering), plus end-to-end lowering to LLVM IR (`mlir-runner`).
- **Out-of-Tree Plugin & Python JIT Execution:** Shared `ArithmeticOpsPlugin.so` loaded into upstream MLIR Python bindings (`ExecutionEngine`) and numerically cross-verified against PyTorch.
- **Regression Testing:** Unified `llvm-lit` + `FileCheck` test suite covering both `.mlir` IR transformations/diagnostics and `.py` JIT execution tests.

> New to MLIR? See **[GUIDE.md](https://github.com/Jereshea/arithmetic-opt/blob/main/GUIDE.md)** for a step-by-step walkthrough of TableGen (`mlir-tblgen`), C++ dialect/op registration, folding, canonicalization, operator fusion, lowering passes, and CMake setup.

---

## Project Structure

```text
arithmetic-opt/
├── CMakeLists.txt                       # Top-level CMake configuration
├── GUIDE.md                             # Step-by-step guide for building, fusing, canonicalizing, and lowering a custom MLIR dialect
├── README.md                            # Project overview, operation summary, and usage
├── archive/                             # Archived early TableGen prototypes & parse-only tests (excluded from active build)
│   ├── arithmeticops_full.td            # Original ODS with broadcasting & WeightedAddOp prototypes
│   ├── add_broadcasting.mlir            # Scalar-to-tensor addition broadcast parse/verify test
│   ├── mul_broadcasting.mlir            # Scalar-to-3D-tensor multiplication broadcast test
│   └── weighted_add.mlir                # Optional operand & F32ArrayAttr weighted addition test
├── include/
│   └── arithmeticops/
│       ├── arithmetic.h                 # Dialect declaration
│       ├── arithmeticop.h               # Operation class declarations & BytecodeOpInterface include
│       ├── arithmeticops.td             # Active TableGen dialect & op definitions (addop, mulop, addcmulop, fusedaddmulop, powerop, reduceminop)
│       ├── ArithmeticOpsFusion.h        # Operator fusion pattern population declaration
│       ├── ArithmeticOpsLowering.h      # Conversion pattern population declaration
│       ├── Passes.h                     # Pass declarations & registration hooks
│       ├── Passes.td                    # TableGen pass definitions (--fuse-arithmetic-ops, --convert-arithmeticops-to-standard)
│       └── CMakeLists.txt               # mlir-tblgen code generation targets
├── lib/
│   └── arithmeticops/
│       ├── arithmetic.cpp               # Dialect initialization, materializeConstant, and Arith/Math/Tensor/Linalg dependentDialects
│       ├── arithmeticop.cpp             # Operation verifiers, fold() methods, and OpRewritePatterns
│       ├── ArithmeticOpsFusion.cpp      # OpRewritePatterns fusing mul + add -> fusedaddmul
│       ├── ArithmeticOpsLowering.cpp    # OpConversionPatterns (add, mul, addcmul, fusedaddmul, power, reduce_min -> arith, math, tensor & linalg)
│       ├── Passes.cpp                   # FuseArithmeticOpsPass & ConvertArithmeticOpsToStandardPass implementations
│       └── CMakeLists.txt               # MLIRArithmeticOps static library target (links MLIRArithDialect, MLIRMathDialect, MLIRTensorDialect, MLIRLinalgDialect)
├── plugin/
│   ├── ArithmeticOpsPlugin.cpp          # Out-of-tree DialectPlugin & PassPlugin entry points (ArithmeticOpsPlugin.so)
│   └── CMakeLists.txt                   # Shared plugin library target
├── scripts/
│   └── check_torch_pow_all_combos.py    # Standalone PyTorch reference script validating accepted vs. rejected torch.pow(out=...) combos
├── lit_tests/
│   ├── CMakeLists.txt                   # Configures lit.site.cfg.py and check-arithmetic target
│   ├── lit.cfg.py                       # llvm-lit suite configuration (.mlir & .py tests, PYTHONPATH, tool substitutions)
│   ├── lit.site.cfg.py.in               # CMake template for build-time paths
│   ├── mlir/                            # FileCheck IR & diagnostic regression tests
│   │   ├── add.mlir                     # Scalar/tensor add lowering tests
│   │   ├── mul.mlir                     # Scalar/tensor mul lowering tests
│   │   ├── addcmul.mlir                 # Tensor addcmul lowering tests
│   │   ├── power.mlir                   # Polymorphic power lowering (math.powf/ipowi), type promotion & verifier diagnostic tests
│   │   ├── reducemin.mlir               # reduce_min lowering (linalg.fill, linalg.reduce, tensor.expand_shape) tests
│   │   ├── reducemin-invalid.mlir       # reduce_min negative verifier diagnostic tests (--verify-diagnostics)
│   │   ├── fuse_addmul.mlir             # mul + add -> fusedaddmul fusion & lowering tests
│   │   ├── canonicalize_add.mlir        # addop folding (x + 0) & AddSelf (x + x -> x * 2) tests
│   │   ├── canonicalize_mul.mlir        # mulop folding (x * 1 -> x, x * 0 -> 0) tests
│   │   ├── canonicalize_addcmul.mlir    # addcmulop folding & structural canonicalization tests
│   │   └── canonicalize_power.mlir      # powerop folding (1 ^ exp -> dense<1>, self ^ 0 -> dense<1>) tests
│   └── python/                          # Upstream MLIR Python ExecutionEngine JIT + PyTorch verification tests
│       ├── add.py                       # Scalar/tensor add JIT execution & PyTorch check
│       ├── mul.py                       # Scalar/tensor mul JIT execution & PyTorch check
│       ├── addcmul.py                   # Tensor addcmul JIT execution & PyTorch check
│       ├── fusedAddMul.py               # Direct fusedaddmul JIT execution & PyTorch check
│       ├── add_mul_fusion.py            # End-to-end fusion pass + JIT execution & PyTorch check
│       ├── power.py                     # Randomized JIT execution across (tensor, tensor), (tensor, scalar), and (scalar, tensor)
│       ├── power_hardcoded_doc_val.py   # PyTorch documentation reference examples for torch.pow cross-verified via JIT
│       └── reducemin.py                 # Single/multi-axis & negative-axis reduce_min JIT execution (with keepdims) & torch.amin check
└── tools/
    ├── arithmetic-opt.cpp               # Standalone MLIR optimizer driver
    └── CMakeLists.txt                   # arithmetic-opt executable target
```

---

## Active Operations, Fusion, Folding & Canonicalization

The active build defines **`addop`**, **`mulop`**, **`addcmulop`**, **`fusedaddmulop`**, **`powerop`**, and **`reduceminop`**, with `dependentDialects = ["mlir::arith::ArithDialect", "mlir::math::MathDialect", "mlir::tensor::TensorDialect", "mlir::linalg::LinalgDialect"]` and `hasConstantMaterializer = 1` declared on the dialect so `--canonicalize` and lowering passes can materialize `arith.constant`, `arith`, `math`, `tensor`, and `linalg` operations seamlessly.

Canonicalization uses a **hybrid `fold()` + `OpRewritePattern` architecture**:
* **`fold()` (`hasFolder = 1`):** Handles in-place identity and zero simplifications that return an existing SSA operand or a constant attribute materialized via `arithmeticops::materializeConstant` (`arith.constant`).
* **`OpRewritePattern` (`hasCanonicalizer = 1`):** Handles structural transformations that replace an operation with newly constructed operations (e.g., `arith.constant`, `tensor.splat`, `arithmeticops.mul`, `arithmeticops.add`).

| Operation | Mnemonic | Traits & Types | `fold()` / Fusion Rules | `OpRewritePattern` / Verifier Rules | Lowering (`--convert-arithmeticops-to-standard`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`addop`** | `arithmeticops.add` | `[Pure, SameOperandsAndResultType]`<br>`I32, F32, I32Tensor, F32Tensor` | • **Fold:** `x + 0 -> x`, `0 + x -> x`<br>• **Fuse (`--fuse-arithmetic-ops`):** `add(mul(a, b), c)` or `add(c, mul(a, b))` -> `fusedaddmul(a, b, c)` | • **`AddSelf` (`--canonicalize`):** `x + x -> arithmeticops.mul(x, 2)` | Lowered to `arith.addi` (integers) or `arith.addf` (floats) |
| **`mulop`** | `arithmeticops.mul` | `[Pure, SameOperandsAndResultType]`<br>`I32, F32, I32Tensor, F32Tensor` | • **Fold:** `x * 1 -> x`, `1 * x -> x`, `x * 0 -> 0`, `0 * x -> 0`<br>• **Fuse (`--fuse-arithmetic-ops`):** Fused into `fusedaddmul` when feeding `add` | *(Handled via `fold()`)* | Lowered to `arith.muli` (integers) or `arith.mulf` (floats) |
| **`fusedaddmulop`** | `arithmeticops.fusedaddmul`<br>`(a * b) + c` | `[Pure, SameOperandsAndResultType]`<br>`a, b, c`: `I32, F32, I32Tensor, F32Tensor` | • Produced by `--fuse-arithmetic-ops` from `mul` + `add` chains (when `mul` has a single `add` user) | *(Fused target op)* | Lowered to `arith.muli`/`mulf` + `arith.addi`/`addf` |
| **`addcmulop`** | `arithmeticops.addcmul`<br>`input + value * (tensor1 * tensor2)` | `[Pure, AllShapesMatch, AllElementTypesMatch]`<br>`input, tensor1, tensor2`: `I32Tensor, F32Tensor`<br>`value`: `I32, F32` | • **Fold:** `input + 0 * (t1 * t2) -> input`<br>• **Fold:** `input + val * (dense<0> * t2) -> input`<br>• **Fold:** `input + val * (t1 * dense<0>) -> input` | • **`Input_Zero`:** `dense<0> + val * (t1 * t2) -> splat(val) * (t1 * t2)`<br>• **`Value_One`:** `input + 1 * (t1 * t2) -> input + (t1 * t2)`<br>• **`Tensor1_One`:** `input + val * (dense<1> * t2) -> input + (splat(val) * t2)`<br>• **`Tensor2_One`:** `input + val * (t1 * dense<1>) -> input + (splat(val) * t1)` | Lowered to `tensor.splat` + `arith.muli`/`mulf` + `arith.addi`/`addf` |
| **`powerop`** | `arithmeticops.power`<br>`self ^ exponent` | `[Pure]`<br>`self, exponent`: `ScalarOrTensor` (`AnySignlessInteger`, `AnyFloat`, `RankedTensorOf<...>`)<br>`out`: `RankedTensorOf<[AnySignlessInteger, AnyFloat]>` | • **Fold:** `dense<1> ^ exponent -> dense<1>` (with type promotion)<br>• **Fold:** `self ^ 0` or `self ^ dense<0> -> dense<1>` | • **Custom `verify()`:** Requires at least one tensor operand, matching tensor shapes with `out`, rejects float inputs when `out` is integer, and rejects compile-time negative integer exponents when `out` is integer | • Casts operands (`sitofp`, `extf`, `truncf`, `bf16<->f16` via `f32`, `extsi`, `trunci`) & splats scalar operands via `tensor.splat`<br>• Lowers to `math.powf` (float output) or `math.ipowi` (integer output) |
| **`reduceminop`** | `arithmeticops.reduce_min`<br>`min(input_tensor, axis, keepdims)` | `[Pure, AllElementTypesMatch<["input_tensor", "out"]>]`<br>`input_tensor, out`: `RankedTensorOf<[AnySignlessInteger, AnyFloat]>`<br>`axis`: `OptionalAttr<DenseI64ArrayAttr>`<br>`keepdims`: `BoolAttr` | *(Reduction target op)* | • **Custom `verify()`:** Normalizes negative axes (`axis + rank`), checks bounds (`[-rank, rank)`), rejects duplicate axes, and validates `out` shape against reduced dimensions (`1` when `keepdims = true`, dropped when `keepdims = false`) | • Initializes output buffer with `+inf` (floats) or signed `MAX` (integers) via `tensor.empty` + `linalg.fill`<br>• Lowers reduction to `linalg.reduce` with `arith.minimumf` / `arith.minsi`<br>• Inserts `tensor.expand_shape` when `keepdims = true` |

> **Archived Prototypes (`archive/`):** Earlier experimental ODS operations (`add_broadcasting_op`, `mul_broadcasting_op`, and `WeightedAddOp`) and their parse-only `.mlir` files are preserved in `archive/` outside the active CMake build tree.

---

## Prerequisites

* **LLVM / MLIR** built from source with Python bindings enabled (`-DMLIR_ENABLE_BINDINGS_PYTHON=ON`, providing `MLIRConfig.cmake`, `LLVMConfig.cmake`, `llvm-lit`, `FileCheck`, `mlir-runner`, and `mlir_core`)
* **CMake** (>= 3.20), **Ninja** or **Make**, and a C++17-compatible compiler (`g++` or `clang++`)
* **Python 3** with `numpy` and `torch` (used in `lit_tests/python/` for numerical verification against JIT-compiled MLIR)

---

## Build Instructions

From the repository root (`$HOME/mlir_assignment/arithmetic-opt`):

```bash
mkdir -p build && cd build

cmake -G Ninja .. \
  -DMLIR_DIR=$HOME/mlir/llvm-project/build/lib/cmake/mlir \
  -DLLVM_DIR=$HOME/mlir/llvm-project/build/lib/cmake/llvm

ninja arithmetic-opt ArithmeticOpsPlugin
```

*(Note: Ensure `-DMLIR_DIR` and `-DLLVM_DIR` point to the LLVM/MLIR build containing `llvm-lit` and `FileCheck` so `lit.site.cfg.py` resolves `LLVM_TOOLS_BINARY_DIR` automatically.)*

---

## Running `lit` Regression Tests (`lit_tests/`)

Both C++ IR transformation/verifier tests (`lit_tests/mlir/*.mlir`) and Python JIT execution tests (`lit_tests/python/*.py`) are unified under `llvm-lit` and `FileCheck`.

### 1. Build and Run the Full `lit` Test Suite via Ninja / CMake

From the repository root (automatically rebuilds `arithmetic-opt` and `ArithmeticOpsPlugin.so` if C++ sources changed):

```bash
ninja -C build check-arithmetic
```

### 2. Run `llvm-lit` Directly (Fast Iteration)

Once `build/lit_tests/lit.site.cfg.py` has been generated by CMake, you can invoke `llvm-lit` directly without triggering a rebuild:

```bash
# Run all tests in lit_tests/ (both mlir/ and python/) with verbose output
$HOME/mlir/llvm-project/build/bin/llvm-lit -v build/lit_tests/

# Run only MLIR IR tests or only Python JIT tests
$HOME/mlir/llvm-project/build/bin/llvm-lit -v build/lit_tests/mlir/
$HOME/mlir/llvm-project/build/bin/llvm-lit -v build/lit_tests/python/

# Run individual test files (pass -a to print stdout even on pass)
$HOME/mlir/llvm-project/build/bin/llvm-lit -v build/lit_tests/mlir/reducemin.mlir
$HOME/mlir/llvm-project/build/bin/llvm-lit -va build/lit_tests/python/reducemin.py
```

### 3. Run an Individual `FileCheck` Pipeline Manually

```bash
./build/bin/arithmetic-opt lit_tests/mlir/reducemin.mlir \
  --convert-arithmeticops-to-standard \
  | $HOME/mlir/llvm-project/build/bin/FileCheck lit_tests/mlir/reducemin.mlir

./build/bin/arithmetic-opt lit_tests/mlir/reducemin-invalid.mlir \
  --split-input-file --verify-diagnostics
```

---

## Running Pass Pipelines on the CLI

### 1. Fuse `mul` + `add` Operations (`--fuse-arithmetic-ops`)

Combine eligible `arithmeticops.mul` and `arithmeticops.add` pairs into `arithmeticops.fusedaddmul`:

```bash
./build/bin/arithmetic-opt lit_tests/mlir/fuse_addmul.mlir --fuse-arithmetic-ops
```

### 2. Run Canonicalization (`--canonicalize`)

Simplify algebraic identities and fold constant zero/one operands across `add`, `mul`, `addcmul`, and `power`:

```bash
./build/bin/arithmetic-opt lit_tests/mlir/canonicalize_add.mlir --canonicalize
./build/bin/arithmetic-opt lit_tests/mlir/canonicalize_mul.mlir --canonicalize
./build/bin/arithmetic-opt lit_tests/mlir/canonicalize_addcmul.mlir --canonicalize
./build/bin/arithmetic-opt lit_tests/mlir/canonicalize_power.mlir --canonicalize
```

### 3. Fuse, Canonicalize, and Lower `arithmeticops` to Standard `arith`, `math`, `tensor` & `linalg` Dialects

Run `--fuse-arithmetic-ops` and `--canonicalize` first to simplify and fuse operations, then convert remaining `arithmeticops` operations into `arith`, `math`, `tensor`, and `linalg` dialect ops:

```bash
./build/bin/arithmetic-opt lit_tests/mlir/fuse_addmul.mlir \
  --fuse-arithmetic-ops \
  --canonicalize \
  --convert-arithmeticops-to-standard

./build/bin/arithmetic-opt lit_tests/mlir/reducemin.mlir \
  --convert-arithmeticops-to-standard

./build/bin/arithmetic-opt lit_tests/mlir/power.mlir \
  --convert-arithmeticops-to-standard -split-input-file -verify-diagnostics
```

### 4. End-to-End Lowering to LLVM IR & JIT Execution (`mlir-runner`)

Chain `arithmetic-opt` with upstream `mlir-opt` and `mlir-runner` to execute fused scalar IR directly on the CPU:

```bash
./build/bin/arithmetic-opt lit_tests/mlir/fuse_addmul.mlir \
  --fuse-arithmetic-ops \
  --convert-arithmeticops-to-standard \
  | $HOME/mlir/llvm-project/build/bin/mlir-opt \
      --convert-arith-to-llvm \
      --convert-func-to-llvm \
      --reconcile-unrealized-casts \
  | $HOME/mlir/llvm-project/build/bin/mlir-runner \
      -e main \
      -entry-point-result=i32 \
      --shared-libs=$HOME/mlir/llvm-project/build/lib/libmlir_runner_utils.so,$HOME/mlir/llvm-project/build/lib/libmlir_c_runner_utils.so
```

---

## Python Bindings & JIT Execution (`lit_tests/python/`)

Rather than maintaining custom `nanobind` bindings, the Python test suite uses **upstream MLIR Python bindings** (`mlir.ir`, `mlir.passmanager`, `mlir.execution_engine`, `mlir.runtime`) and loads `build/lib/ArithmeticOpsPlugin.so` via MLIR's standard C-ABI plugin hooks (`mlirGetDialectPluginInfo` and `mlirGetPassPluginInfo`). Each test lowers `arithmeticops` IR to LLVM, executes it via `ExecutionEngine`, and numerically cross-checks scalar (`i32`, `f32`) and tensor outputs against **PyTorch** (`torch.equal` / `torch.allclose`).

> New to MLIR? See **[PYTHON_BINDINGS.md](https://github.com/Jereshea/arithmetic-opt/blob/main/PYTHON_BINDINGS.md)** for a step-by-step walkthrough.

To run an individual Python test directly (printing outputs) or pipe through `FileCheck`:

```bash
PYTHONPATH=$HOME/mlir/llvm-project/build/tools/mlir/python_packages/mlir_core \
  python lit_tests/python/reducemin.py

PYTHONPATH=$HOME/mlir/llvm-project/build/tools/mlir/python_packages/mlir_core \
  python lit_tests/python/reducemin.py | \
  $HOME/mlir/llvm-project/build/bin/FileCheck lit_tests/python/reducemin.py

# Run standalone PyTorch out= parity reference check for all accepted/rejected powerop combos
python scripts/check_torch_pow_all_combos.py
```