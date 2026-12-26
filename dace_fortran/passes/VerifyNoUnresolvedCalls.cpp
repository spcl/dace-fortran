// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// Fails on any call to an external declaration that is no Flang runtime or libm function.

#include "flang/Optimizer/Dialect/FIROps.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSet.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"
#include "passes/Passes.h"

namespace hlfir_bridge {

namespace {

/// True for the Flang runtime, the libm entries math intrinsics lower to and a few C stdlib calls.  Intentionally
/// narrow, so that unresolved kernels are not swallowed.
bool isAllowedCallee(llvm::StringRef name) {
  if (name.starts_with("_Fortran")) return true;
  static const llvm::StringSet<> kAllowed = {
      "sinf", "cosf", "tanf",   "expf",  "logf",   "sqrtf", "powf",  "sin",  "cos",    "tan",  "exp",   "log",
      "sqrt", "pow",  "atan2f", "atan2", "hypotf", "hypot", "fabsf", "fabs", "malloc", "free", "abort",
  };
  return kAllowed.contains(name);
}

struct VerifyNoUnresolvedCallsPass
    : public mlir::PassWrapper<VerifyNoUnresolvedCallsPass, mlir::OperationPass<mlir::ModuleOp>> {
  // NOLINTNEXTLINE(misc-const-correctness): 'id' is defined by the LLVM MLIR_DEFINE_*_TYPE_ID macro.
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VerifyNoUnresolvedCallsPass)

  llvm::StringRef getArgument() const final { return "hlfir-verify-no-unresolved-calls"; }
  llvm::StringRef getDescription() const final {
    return "Fail if any fir.call still resolves to an external "
           "declaration outside the runtime/intrinsic allowlist.";
  }

  void runOnOperation() override {
    auto module = getOperation();
    mlir::SymbolTable symTab(module);

    // Each missing callee once, in first-seen order.
    std::string missing;
    llvm::StringSet<> seen;
    auto checkCallee = [&](llvm::StringRef name) {
      auto callee = symTab.lookup<mlir::func::FuncOp>(name);
      if (callee && !callee.isDeclaration()) return;
      if (isAllowedCallee(name) || !seen.insert(name).second) return;
      missing += " ";
      missing += name;
    };
    module.walk([&](fir::CallOp call) {
      if (auto sym = call.getCallee()) checkCallee(sym->getLeafReference().getValue());
    });
    module.walk([&](mlir::func::CallOp call) { checkCallee(call.getCallee()); });

    if (missing.empty()) return;
    module.emitError() << "unresolved calls after inlining (missing HLFIR inputs?):" << missing;
    signalPassFailure();
  }
};

}  // namespace

std::unique_ptr<mlir::Pass> createVerifyNoUnresolvedCallsPass() {
  return std::make_unique<VerifyNoUnresolvedCallsPass>();
}

}  // namespace hlfir_bridge
