// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// Deletes calls into flang's Fortran I/O runtime (WRITE, PRINT, OPEN, ...), which the SDFG does not model.

#include "flang/Optimizer/Builder/FIRBuilder.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Debug.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Pass/Pass.h"
#include "passes/Passes.h"

#define DEBUG_TYPE "strip-runtime-io"

namespace hlfir_bridge {

namespace {

/// ``_FortranAio`` is the prefix flang uses for every Fortran I/O
/// runtime entry point.  No non-IO symbol shares this prefix, so a
/// pure-prefix match is unambiguous.
constexpr llvm::StringLiteral kFortranIoPrefix = "_FortranAio";

/// Build a benign constant of ``ty`` immediately before ``call`` to
/// replace one of its results.  Returns ``nullptr`` if the result type
/// isn't one of the three the Fortran I/O runtime is known to produce.
mlir::Value makeReplacement(mlir::OpBuilder& builder, mlir::Location loc, mlir::Type ty) {
  // ``i1`` (per-item ``Output*`` / ``Input*`` status) and ``i32``
  // (final ``EndIoStatement`` iostat code) -> a plain ``arith.constant``
  // of zero.  Zero is also the canonical "no error" iostat value, so
  // any user that reads ``WRITE(..., IOSTAT=ios)`` into a variable sees
  // the success path.
  if (auto intTy = mlir::dyn_cast<mlir::IntegerType>(ty)) {
    return builder.create<mlir::arith::ConstantOp>(loc, builder.getIntegerAttr(intTy, 0));
  }
  // ``!fir.ref<i8>`` (the IO cookie threaded between ``Begin*`` and
  // subsequent ``Output*`` / ``End*`` calls) -> ``fir.zero_bits``,
  // which is the standard FIR null pointer.  Every downstream
  // consumer of this cookie is itself a ``_FortranAio*`` call we'll
  // also erase, so the null never escapes the stripped IO sequence.
  if (mlir::isa<fir::ReferenceType>(ty)) {
    return builder.create<fir::ZeroOp>(loc, ty);
  }
  return {};
}

// ---------------------------------------------------------------------------
// The pass.
// ---------------------------------------------------------------------------

struct StripRuntimeIoPass : public mlir::PassWrapper<StripRuntimeIoPass, mlir::OperationPass<mlir::ModuleOp>> {
  // NOLINTNEXTLINE(misc-const-correctness): 'id' is defined by the LLVM MLIR_DEFINE_*_TYPE_ID macro.
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(StripRuntimeIoPass)

  llvm::StringRef getArgument() const final { return "hlfir-strip-runtime-io"; }
  llvm::StringRef getDescription() const final {
    return "Delete fir.call ops to flang's _FortranAio* I/O runtime that "
           "target "
           "stdout / stderr (WRITE * / PRINT / stop_clock diagnostic).  File-"
           "bound IO chains (anything reaching a SetFile call) are preserved "
           "for the AST-extraction-time recognizer.";
  }

  /// True iff ``func`` contains a ``_FortranAioSetFile`` call.  The
  /// SetFile runtime entry is emitted by every ``OPEN (..., FILE=
  /// '...')`` lowering, so its presence in a function is a tight
  /// proxy for "this function does file-bound I/O somewhere".  Per-
  /// function scope works because each subroutine's IO chains are
  /// self-contained: an ``OPEN`` and the ``READ`` / ``WRITE`` /
  /// ``CLOSE`` that use its unit all live inside the same
  /// ``func.func``.
  static bool funcTouchesFile(mlir::func::FuncOp func) {
    bool found = false;
    func.walk([&](fir::CallOp call) {
      if (found) return mlir::WalkResult::interrupt();
      auto sym = call.getCallee();
      if (sym && sym->getLeafReference().getValue().contains("SetFile")) {
        found = true;
        return mlir::WalkResult::interrupt();
      }
      return mlir::WalkResult::advance();
    });
    return found;
  }

  void runOnOperation() override {
    auto module = getOperation();
    llvm::SmallVector<fir::CallOp, 32> toErase;

    module.walk([&](mlir::func::FuncOp func) {
      // Functions that touch file IO (any ``SetFile`` call in scope)
      // keep their entire ``_FortranAio*`` chain intact -- the AST-
      // extraction-time recognizer needs to walk the SetFile +
      // BeginExternal* + EndIoStatement sequence to map ``OPEN`` /
      // ``READ`` / ``WRITE`` / ``CLOSE`` to library nodes.
      // Functions that don't touch file IO are diagnostic-only
      // (stdout writes, PRINT, stop_clock chatter); we strip
      // everything in them so ``hlfir-inline-all`` doesn't walk
      // their cookie chains.
      if (funcTouchesFile(func)) return;
      func.walk([&](fir::CallOp call) {
        auto sym = call.getCallee();
        if (!sym) return;
        llvm::StringRef const name = sym->getLeafReference().getValue();
        if (!name.starts_with(kFortranIoPrefix)) return;
        mlir::OpBuilder builder(call);
        bool allReplaced = true;
        for (auto res : call.getResults()) {
          mlir::Value const repl = makeReplacement(builder, call.getLoc(), res.getType());
          if (!repl) {
            LLVM_DEBUG(llvm::dbgs() << "StripRuntimeIo: refusing to strip " << name << " -- result type unsupported\n");
            allReplaced = false;
            break;
          }
          res.replaceAllUsesWith(repl);
        }
        if (allReplaced) toErase.push_back(call);
      });
    });

    for (auto call : toErase) call->erase();

    LLVM_DEBUG(llvm::dbgs() << "StripRuntimeIo: erased " << toErase.size() << " stdout-bound _FortranAio* call(s)\n");
  }
};

}  // anonymous namespace

std::unique_ptr<mlir::Pass> createStripRuntimeIoPass() { return std::make_unique<StripRuntimeIoPass>(); }

}  // namespace hlfir_bridge
