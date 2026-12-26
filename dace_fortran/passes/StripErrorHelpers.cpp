// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// Deletes calls to abort-style error helpers (errore, finish, ...): error paths are not modeled.

#include "flang/Optimizer/Dialect/FIROps.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "passes/Passes.h"

#define DEBUG_TYPE "strip-error-helpers"

namespace hlfir_bridge {

namespace {

/// Fortran names (lowercase) from CLOUDSC / ECRAD / ICON / QE / NPB.
const llvm::StringSet<> kStripped = {
    "errore",                // Quantum ESPRESSO
    "error",                 // generic
    "finish",                // ICON
    "abort_mpi",             // ICON, wraps MPI_Abort
    "mpi_abort",             // bare MPI_Abort (abort_mpi inlined first)
    "abor1",                 // ECMWF IFS
    "abor1_sfx",             // ECMWF IFS SURFEX
    "upf_error",             // Quantum ESPRESSO UPF
    "fftx_error__",          // Quantum ESPRESSO FFTXlib
    "fftx_error_uniform__",  // Quantum ESPRESSO FFTXlib
    "radiation_abort",       // ECRAD
    "dwarning",              // ECRAD
    // Timing and NVTX markers, not modeled either.  Inlining them would drag in unresolvable runtime functions.
    "start_clock",     // Quantum ESPRESSO
    "stop_clock",      // Quantum ESPRESSO
    "nvtxstartrange",  // NVIDIA NVTX (QE GPU port)
    "nvtxendrange",    // NVIDIA NVTX (QE GPU port)
};

struct StripErrorHelpersPass : public mlir::PassWrapper<StripErrorHelpersPass, mlir::OperationPass<mlir::ModuleOp>> {
  // NOLINTNEXTLINE(misc-const-correctness): 'id' is defined by the LLVM MLIR_DEFINE_*_TYPE_ID macro.
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(StripErrorHelpersPass)

  llvm::StringRef getArgument() const final { return "hlfir-strip-error-helpers"; }
  llvm::StringRef getDescription() const final {
    return "Delete fir.call ops whose callee matches a known abort-style "
           "error helper name (errore, finish, abor1, ...).  Runs before "
           "hlfir-inline-all to keep multi-block error helpers out of the "
           "inliner's hands.";
  }

  void runOnOperation() override {
    auto module = getOperation();

    llvm::SmallVector<fir::CallOp, 16> toErase;
    module.walk([&](fir::CallOp call) {
      auto sym = call.getCallee();
      if (!sym) return;  // indirect call
      // The last ``P`` segment of the mangled name (``_QMmodPerrore``).  A name without ``P`` is taken whole
      // (npos + 1 == 0).
      llvm::StringRef const name = sym->getLeafReference();
      if (!kStripped.contains(name.substr(name.rfind('P') + 1).lower())) return;

      // A function-style helper would need its result replaced, so leave it.
      if (call->getNumResults() != 0) {
        LLVM_DEBUG(llvm::dbgs() << "StripErrorHelpers: refusing to strip " << *sym << " -- call has "
                                << call->getNumResults() << " result(s); needs explicit rewrite\n");
        return;
      }

      toErase.push_back(call);
    });

    for (auto call : toErase) call->erase();

    LLVM_DEBUG(llvm::dbgs() << "StripErrorHelpers: erased " << toErase.size() << " error-helper call site(s)\n");
  }
};

}  // anonymous namespace

std::unique_ptr<mlir::Pass> createStripErrorHelpersPass() { return std::make_unique<StripErrorHelpersPass>(); }

}  // namespace hlfir_bridge
