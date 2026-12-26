// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// Deletes calls to abort-style error helpers (errore, finish, ...): error paths are not modeled.

#include <string>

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

// ---------------------------------------------------------------------------
// Default error-helper names.
// ---------------------------------------------------------------------------
//
// Covers names observed in CLOUDSC / ECRAD / ICON / QE / NPB.  Each entry is
// the *Fortran* name (lowercase); the symbol-name matcher below compares the
// last ``P``-delimited segment of the mangled name (``_QMfooPerrore`` ->
// ``errore``, ``_QPerrore`` -> ``errore``) so a single entry catches both
// module-procedure and free-subroutine forms.
const char* const kDefaultErrorHelpers[] = {
    "errore",                // Quantum ESPRESSO
    "error",                 // generic; many codes
    "finish",                // ICON
    "abort_mpi",             // ICON -- wraps MPI_Abort; noreturn error-abort path
    "mpi_abort",             // bare MPI_Abort (if the abort_mpi wrapper was inlined first)
    "abor1",                 // ECMWF IFS
    "abor1_sfx",             // ECMWF IFS SURFEX
    "upf_error",             // Quantum ESPRESSO UPF
    "fftx_error__",          // Quantum ESPRESSO FFTXlib
    "fftx_error_uniform__",  // Quantum ESPRESSO FFTXlib
    "radiation_abort",       // ECRAD
    "dwarning",              // ECRAD
    // ---- Diagnostic timing / annotation subroutines.  These are not
    // error abort paths but they're equally orthogonal to the bridge's
    // numerical-equivalence contract: they wrap timing instrumentation
    // and NVTX range markers that the SDFG does not model.  Stripping
    // the CALL keeps their inlined bodies (which would otherwise drag
    // in unresolvable runtime functions like ``f_tcpu`` / ``f_wall``)
    // out of ``hlfir-inline-all``.  Same trailing-``P``-segment
    // demangling as the error helpers, so module-procedure forms
    // (``_QMtiming_modPstart_clock``) match the same entries.
    "start_clock",     // Quantum ESPRESSO timing
    "stop_clock",      // Quantum ESPRESSO timing
    "nvtxstartrange",  // NVIDIA NVTX range marker (QE GPU port)
    "nvtxendrange",    // NVIDIA NVTX range marker (QE GPU port)
};

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Return the trailing ``P``-delimited segment of a flang-mangled name.
///
///   ``_QMmodPname`` -> ``name``
///   ``_QPname``     -> ``name``
///   ``name``        -> ``name``
///
/// Lowercased so the comparison against the default name table is
/// case-insensitive.
std::string demangleTail(llvm::StringRef sym) {
  auto last_p = sym.rfind('P');
  llvm::StringRef const tail = last_p == llvm::StringRef::npos ? sym : sym.substr(last_p + 1);
  // ``_QQ`` / numeric mangled suffixes never carry a tail ``P`` in the
  // function-name segment, so the rfind('P') is safe for the cases we
  // care about.  Lowercase manually (StringRef has no .lower()).
  std::string out;
  out.reserve(tail.size());
  for (char const c : tail) out.push_back(static_cast<char>(std::tolower(c)));
  return out;
}

/// The match set.
llvm::StringSet<> buildMatchSet() {
  llvm::StringSet<> names;
  for (const char* d : kDefaultErrorHelpers) names.insert(d);
  return names;
}

// ---------------------------------------------------------------------------
// The pass.
// ---------------------------------------------------------------------------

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
    llvm::StringSet<> names = buildMatchSet();

    llvm::SmallVector<fir::CallOp, 16> toErase;
    module.walk([&](fir::CallOp call) {
      auto sym = call.getCallee();
      if (!sym) return;  // indirect call
      std::string const tail = demangleTail(sym->getLeafReference());
      if (!names.contains(tail)) return;

      // Defensive: only strip CALL-style (no SSA result) sites.
      // A function-style error helper that returns a status code would
      // need a more surgical rewrite (replace the call with a constant
      // zero / success value) -- we don't speculate on the return type.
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
