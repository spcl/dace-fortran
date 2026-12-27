// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// ============================================================================
// StripCharacterRuntime.cpp  --  Delete calls to flang's Fortran character
//                                runtime that don't carry numerical content.
// ============================================================================
// Problem:
//     Fortran string operations (``CHARACTER`` comparisons, ``TRIM``,
//     ``ADJUSTL`` / ``ADJUSTR``, etc.) lower to opaque runtime calls
//     into ``_FortranACharacter*`` library entries:
//
//       %res = fir.call @_FortranACharacterCompareScalar1(
//                  %a, %b, %la, %lb) : (... ) -> i32
//
//     Flang inlines these from helper routines like ``start_clock(name)``
//     that dispatch on a name string by scanning a clock-name table.
//     The bridge's SDFG is a numerical-equivalence model -- string-keyed
//     dispatch into diagnostic / timing code is orthogonal to that
//     contract.  Worse, the runtime call's i32 result is consumed by
//     ``arith.cmpi`` chains the AST builder traces with ``leafExpr``,
//     and the runtime callee is not recognised: the renderer falls
//     through to ``?``, then ``emit_scalar_assign`` emits
//     ``_out = (? == 0)`` and DaCe's ``ast.parse`` rejects it.
//
// Approach:
//     Walk the module for every ``fir.call`` whose callee starts with
//     ``_FortranACharacter`` (LLVM 22: ``hlfir.cmpchar`` too).  A COMPARE of
//     two known strings folds to its Fortran result: both operands are traced
//     through the inlined dummies to the literals the callers pass, so
//     ``CALL addusxx_g(..., 'r', ...)`` takes the ``flag == 'r'`` arm.
//     A dummy of the entry takes the value the build gives it
//     (``character_values``); without one the pass FAILS, as only the
//     caller knows which arm runs.  Any other entity of unknown value (a
//     local buffer, a module variable) folds per literal: the first literal
//     it is tested against reads as equal, every other literal as not-equal,
//     and the pass WARNS.  The canonicalizer then bakes the
//     chosen dispatch arm AND drops the sibling arms -- including the
//     separate input-validation IFs that reference them, which would otherwise
//     keep the dead arms' optionals on the SDFG's call surface (QE addusxx_g /
//     newdxx_g).
//     Every other character call keeps the benign ``0``.  Calls with no result
//     (``Trim``) get erased outright -- the destination box stays
//     uninitialised, but the bridge doesn't model character data
//     anyway and the downstream chain dies in the AST builder's
//     character handler.
//
// Safety:
//     - Pure deletion + result replacement; never synthesises an
//       abort or a return.  Matches the bridge's existing
//       ``hlfir-strip-error-helpers`` / ``hlfir-strip-runtime-io``
//       contract: stay in the no-error, no-output path of the source.
//     - A non-character ``fir.call`` is untouched (the match is on
//       the callee symbol prefix, not the signature).
//     - Calls with result types the pass doesn't recognise are
//       skipped with a debug log message; downstream uses are left
//       alone.
//
// Pre-requisites:
//     Runs AFTER ``hlfir-inline-all``: only then is the literal a caller
//     passes visible at the compare in the callee.
// ============================================================================

#include <algorithm>
#include <optional>
#include <string>

#include "flang/Optimizer/Builder/FIRBuilder.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Debug.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/Pass/Pass.h"
#include "passes/Passes.h"

#define DEBUG_TYPE "strip-character-runtime"

namespace hlfir_bridge {

namespace {

/// ``_FortranACharacter`` is the prefix flang uses for every
/// character-domain runtime entry point.  No non-character symbol
/// shares this prefix.
constexpr llvm::StringLiteral kFortranCharPrefix = "_FortranACharacter";

/// Constant length of the character type behind ``type``, or -1.
int64_t characterLength(mlir::Type type) {
  auto charTy = mlir::dyn_cast<fir::CharacterType>(fir::unwrapSequenceType(fir::unwrapPassByRefType(type)));
  return charTy && charTy.hasConstantLen() ? charTy.getLen() : -1;
}

/// A character operand traced to the entity that holds its value.
struct CharSource {
  mlir::Value root;
  /// Shortest constant length on the way: a ``CHARACTER(LEN=1)`` dummy sees one character of its actual.
  int64_t length = -1;
};

/// Trace ``v`` through loads, conversions, boxes and the dummies of inlined procedures, so two references to one
/// entity get the same root and a literal actual is the root of the dummy it is passed to. A local, a global and a
/// ``VALUE`` dummy (a copy the callee may change) are entities of their own; the entry's dummy ends at its argument.
CharSource charSource(mlir::Value v) {
  CharSource source;
  while (auto* def = v.getDefiningOp()) {
    if (auto load = mlir::dyn_cast<fir::LoadOp>(def)) {
      v = load.getMemref();
    } else if (auto conv = mlir::dyn_cast<fir::ConvertOp>(def)) {
      v = conv.getValue();
    } else if (auto emb = mlir::dyn_cast<fir::EmboxCharOp>(def)) {
      v = emb.getMemref();
    } else if (auto unbox = mlir::dyn_cast<fir::UnboxCharOp>(def)) {
      v = unbox.getBoxchar();
    } else if (auto associate = mlir::dyn_cast<hlfir::AssociateOp>(def)) {
      v = associate.getSource();
    } else if (auto expr = mlir::dyn_cast<hlfir::AsExprOp>(def)) {
      v = expr.getVar();
    } else if (auto decl = mlir::dyn_cast<hlfir::DeclareOp>(def)) {
      using Flags = fir::FortranVariableFlagsEnum;
      auto const attrs = decl.getFortranAttrs().value_or(Flags::None);
      bool const literal = bitEnumContainsAny(attrs, Flags::parameter);
      bool const dummy = decl.getDummyScope() && !bitEnumContainsAny(attrs, Flags::value);
      if (!literal && !dummy) {
        v = decl.getResult(0);  // both results are the entity
        break;
      }
      int64_t const length = characterLength(decl.getMemref().getType());
      if (length >= 0 && (source.length < 0 || length < source.length)) source.length = length;
      v = decl.getMemref();
    } else {
      break;
    }
  }
  source.root = v;
  return source;
}

/// The Fortran name of the character entity ``root``.
std::string entityName(mlir::Value root) {
  if (auto arg = mlir::dyn_cast<mlir::BlockArgument>(root)) {
    if (auto func = mlir::dyn_cast<mlir::func::FuncOp>(arg.getOwner()->getParentOp()))
      if (auto name = func.getArgAttrOfType<mlir::StringAttr>(arg.getArgNumber(), "fir.bindc_name")) return name.str();
  } else if (auto decl = root.getDefiningOp<hlfir::DeclareOp>()) {
    // ``_QMmodFprocEname``: names are lower case, so the last ``E`` starts the entity
    return decl.getUniqName().getValue().rsplit('E').second.str();
  }
  return "<expression>";
}

/// Whether ``root`` is a dummy of the entry, whose value only the caller of the SDFG knows.
bool isEntryDummy(mlir::Value root) {
  auto arg = mlir::dyn_cast<mlir::BlockArgument>(root);
  auto func = arg ? mlir::dyn_cast<mlir::func::FuncOp>(arg.getOwner()->getParentOp()) : mlir::func::FuncOp();
  return func && !func.isPrivate();
}

/// The value the build states for the entry dummy ``root`` (``hlfir.character_values``), if it does.
std::optional<std::string> statedValue(mlir::Value root, mlir::ModuleOp module) {
  auto values = module->getAttrOfType<mlir::DictionaryAttr>("hlfir.character_values");
  if (!values || !isEntryDummy(root)) return std::nullopt;
  auto value = values.getAs<mlir::StringAttr>(entityName(root));
  return value ? std::optional<std::string>(value.str()) : std::nullopt;
}

/// The text of the character literal ``root`` is, if it is one. Flang materialises every literal as a
/// ``fir.address_of`` of a constant ``fir.global`` whose body is a single ``fir.string_lit``.
std::optional<std::string> literalText(mlir::Value root, mlir::ModuleOp module) {
  auto addr = root.getDefiningOp<fir::AddrOfOp>();
  if (!addr) return std::nullopt;
  auto global = module.lookupSymbol<fir::GlobalOp>(addr.getSymbol().getLeafReference());
  if (!global || !global.getConstant().value_or(false)) return std::nullopt;
  std::optional<std::string> text;
  global.walk([&](fir::StringLitOp lit) {
    if (auto str = mlir::dyn_cast<mlir::StringAttr>(lit.getValue())) text = str.getValue().str();
  });
  return text;
}

/// The string ``source`` holds, if it is known when the SDFG is built, cut to the length the compare sees.
std::optional<std::string> knownText(const CharSource& source, mlir::ModuleOp module) {
  auto text = literalText(source.root, module);
  if (!text) text = statedValue(source.root, module);
  if (text && source.length >= 0 && static_cast<int64_t>(text->size()) > source.length) text->resize(source.length);
  return text;
}

/// Fortran order of two strings, the shorter one padded with blanks: negative, 0 or positive.
int compareStrings(llvm::StringRef a, llvm::StringRef b) {
  size_t const size = std::max(a.size(), b.size());
  for (size_t i = 0; i < size; ++i) {
    unsigned char const x = i < a.size() ? a[i] : ' ';
    unsigned char const y = i < b.size() ? b[i] : ' ';
    if (x != y) return x < y ? -1 : 1;
  }
  return 0;
}

/// The literal each entity of unknown value is taken to hold: the first one it is tested against, whose arm the
/// canonicalizer then bakes.
///
/// Folding against ONE literal is consistent everywhere the entity appears. Folding EVERY compare to "equal" would
/// leave a routine's separate input-validation IFs consulting the dead arms: QE's addusxx_g then demanded the 'r'
/// arm's optionals be present while its 'c' arm computed, and those arrays stayed on the SDFG's call surface.
class LiteralSelection {
 public:
  /// Whether a compare of ``var`` against ``lit`` is the selected arm; the first literal seen wins. Reports ``var``
  /// once: an error for a dummy of the entry, a warning otherwise.
  bool selects(mlir::Value var, llvm::StringRef lit, mlir::Location loc) {
    auto const [it, inserted] = selected.try_emplace(var, lit.str());
    if (inserted && isEntryDummy(var)) {
      failed = true;
      mlir::emitError(loc) << "hlfir-strip-character-runtime: the entry tests its character argument '"
                           << entityName(var) << "', whose value only the caller knows; state it when building the "
                           << "SDFG, e.g. character_values={\"" << entityName(var) << "\": \"" << lit << "\"}";
    } else if (inserted) {
      mlir::emitWarning(loc) << "hlfir-strip-character-runtime: the value of character '" << entityName(var)
                             << "' is not known when the SDFG is built; every compare is folded as if it were '" << lit
                             << "'";
    }
    return llvm::StringRef(it->second).equals_insensitive(lit);
  }

  /// Whether an entry dummy without a stated value was tested.
  bool failed = false;

 private:
  llvm::DenseMap<mlir::Value, std::string> selected;
};

/// Order of the operands of one character compare: negative, 0 or positive. Two known strings compare as Fortran
/// does. An unknown one equals the literal selected for it and no other; two unknown ones count as equal.
int foldCharCompare(mlir::Value lhs, mlir::Value rhs, mlir::ModuleOp module, mlir::Location loc,
                    LiteralSelection& selection) {
  CharSource const left = charSource(lhs);
  CharSource const right = charSource(rhs);
  auto const leftText = knownText(left, module);
  auto const rightText = knownText(right, module);
  if (leftText && rightText) return compareStrings(*leftText, *rightText);
  if (!leftText && !rightText) return 0;
  return selection.selects(leftText ? right.root : left.root, leftText ? *leftText : *rightText, loc) ? 0 : 1;
}

/// Build a benign constant of ``ty`` immediately before ``call`` to
/// replace one of its results.  Returns ``nullptr`` if the result
/// type isn't one of the integer types the Fortran character
/// runtime is known to produce (currently always ``i32``).
mlir::Value makeReplacement(mlir::OpBuilder& builder, mlir::Location loc, mlir::Type ty, int value) {
  if (auto intTy = mlir::dyn_cast<mlir::IntegerType>(ty)) {
    return builder.create<mlir::arith::ConstantOp>(loc, builder.getIntegerAttr(intTy, value));
  }
  return {};
}

/// Result of ``pred`` for operands in ``order`` (negative, 0 or positive).
bool predicateHolds(mlir::arith::CmpIPredicate pred, int order) {
  using P = mlir::arith::CmpIPredicate;
  switch (pred) {
    case P::eq:
      return order == 0;
    case P::ne:
      return order != 0;
    case P::slt:
    case P::ult:
      return order < 0;
    case P::sle:
    case P::ule:
      return order <= 0;
    case P::sgt:
    case P::ugt:
      return order > 0;
    case P::sge:
    case P::uge:
      return order >= 0;
  }
  llvm_unreachable("unknown integer predicate");
}

void stripCmpChar(mlir::ModuleOp module, LiteralSelection& selection) {
  llvm::SmallVector<hlfir::CmpCharOp, 8> toErase;
  module.walk([&](hlfir::CmpCharOp cmp) {
    int const order = foldCharCompare(cmp.getLchr(), cmp.getRchr(), module, cmp.getLoc(), selection);
    mlir::OpBuilder builder(cmp);
    auto repl = builder.create<mlir::arith::ConstantOp>(cmp.getLoc(),
                                                        builder.getBoolAttr(predicateHolds(cmp.getPredicate(), order)));
    cmp.getResult().replaceAllUsesWith(repl);
    toErase.push_back(cmp);
  });
  for (auto cmp : toErase) cmp->erase();
  LLVM_DEBUG(llvm::dbgs() << "StripCharacterRuntime: folded " << toErase.size() << " hlfir.cmpchar op(s)\n");
}

struct StripCharacterRuntimePass
    : public mlir::PassWrapper<StripCharacterRuntimePass, mlir::OperationPass<mlir::ModuleOp>> {
  // NOLINTNEXTLINE(misc-const-correctness): 'id' is defined by the LLVM MLIR_DEFINE_*_TYPE_ID macro.
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(StripCharacterRuntimePass)

  llvm::StringRef getArgument() const final { return "hlfir-strip-character-runtime"; }
  llvm::StringRef getDescription() const final {
    return "Delete fir.call ops to flang's _FortranACharacter* runtime "
           "(string compare / Trim / Adjust / ...) -- the bridge's "
           "numerical-equivalence contract does not model character data.";
  }

  void runOnOperation() override {
    auto module = getOperation();
    llvm::SmallVector<fir::CallOp, 32> toErase;
    LiteralSelection selection;

    module.walk([&](fir::CallOp call) {
      auto sym = call.getCallee();
      if (!sym) return;
      llvm::StringRef const name = sym->getLeafReference().getValue();
      if (!name.starts_with(kFortranCharPrefix)) return;

      // ``CompareScalar<kind>(%a, %b, %la, %lb) -> i32`` returns the order of the strings, 0 for equal.
      int compareResult = 0;
      if (name.contains("Compare") && call.getArgs().size() >= 2)
        compareResult = foldCharCompare(call.getArgs()[0], call.getArgs()[1], module, call.getLoc(), selection);

      mlir::OpBuilder builder(call);
      bool allReplaced = true;
      for (auto res : call.getResults()) {
        mlir::Value const repl = makeReplacement(builder, call.getLoc(), res.getType(), compareResult);
        if (!repl) {
          LLVM_DEBUG(llvm::dbgs() << "StripCharacterRuntime: refusing to strip " << name
                                  << " -- result type unsupported\n");
          allReplaced = false;
          break;
        }
        res.replaceAllUsesWith(repl);
      }
      if (allReplaced) toErase.push_back(call);
    });

    for (auto call : toErase) call->erase();

    LLVM_DEBUG(llvm::dbgs() << "StripCharacterRuntime: erased " << toErase.size() << " _FortranACharacter* call(s)\n");

    stripCmpChar(module, selection);
    if (selection.failed) signalPassFailure();
  }
};

}  // anonymous namespace

std::unique_ptr<mlir::Pass> createStripCharacterRuntimePass() { return std::make_unique<StripCharacterRuntimePass>(); }

}  // namespace hlfir_bridge
