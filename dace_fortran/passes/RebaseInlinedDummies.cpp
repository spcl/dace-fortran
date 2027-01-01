// Copyright 2027 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// Moves the subscripts of an inlined dummy to the lower bounds of its actual, whose name the bridge gives them.

#include "bridge/trace_utils.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "passes/PassUtils.h"
#include "passes/Passes.h"

namespace hlfir_bridge {

namespace {

/// The lower bound of one dimension: a constant or a value.
struct Bound {
  std::optional<int64_t> constant;
  mlir::Value value;

  static Bound of(int64_t c) { return {c, {}}; }
  static Bound of(mlir::Value v) { return {traceConstInt(v), v}; }

  bool operator==(const Bound& other) const {
    if (constant || other.constant) return constant == other.constant;
    return peel(value) == peel(other.value);
  }

  static mlir::Value peel(mlir::Value v) {
    while (auto cv = v ? v.getDefiningOp<fir::ConvertOp>() : nullptr) v = cv.getValue();
    return v;
  }
};

using Bounds = llvm::SmallVector<Bound, 4>;

/// Whether ALLOCATE or a pointer association sets the bounds after the declare.
bool boundsSetLater(hlfir::DeclareOp decl) {
  return hasFortranAttr(decl.getFortranAttrs(),
                        fir::FortranVariableFlagsEnum::allocatable | fir::FortranVariableFlagsEnum::pointer);
}

struct RebaseInlinedDummiesPass
    : public mlir::PassWrapper<RebaseInlinedDummiesPass, mlir::OperationPass<mlir::ModuleOp>> {
  // NOLINTNEXTLINE(misc-const-correctness): 'id' is defined by the LLVM MLIR_DEFINE_*_TYPE_ID macro.
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(RebaseInlinedDummiesPass)

  /// ``records``: only arrays of records, before ``hlfir-flatten-structs`` replaces them by their members.
  explicit RebaseInlinedDummiesPass(bool records) : records(records) {}
  RebaseInlinedDummiesPass(const RebaseInlinedDummiesPass&) = default;

  llvm::StringRef getArgument() const final {
    return records ? "hlfir-rebase-inlined-record-dummies" : "hlfir-rebase-inlined-dummies";
  }
  llvm::StringRef getDescription() const final {
    return "Count the subscripts of an inlined dummy from the lower bounds of its actual argument.";
  }

  void runOnOperation() override {
    llvm::SmallVector<hlfir::DeclareOp, 32> declares;
    getOperation().walk([&](hlfir::DeclareOp decl) { declares.push_back(decl); });
    // An actual is declared before the dummies that name it, so its own subscripts are settled first.
    for (auto decl : declares) {
      if (decl->hasAttr(kRebasedDummyAttr) || boundsSetLater(decl) || decl->hasAttr(kLbHintAttr)) continue;
      int const rank = arrayRankOf(decl.getResult(0));
      auto const seq = mlir::dyn_cast<fir::SequenceType>(unwrapFIRWrappers(decl.getResult(0).getType()));
      if (records != (seq && mlir::isa<fir::RecordType>(seq.getEleTy()))) continue;
      auto storage = asAssumedShapeAlias(decl);
      if (!storage || rank <= 0) continue;
      while (auto outer = asAssumedShapeAlias(storage)) storage = outer;
      if (arrayRankOf(storage.getResult(0)) != rank) continue;
      // The subscripts of ``x % member(k)`` are the member's.
      llvm::SmallVector<hlfir::DesignateOp, 8> subscripted;
      for (mlir::Value const result : decl.getResults())
        for (auto* user : result.getUsers())
          if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(user);
              dg && dg.getMemref() == result && !dg.getComponentAttr() && !dg.getIndices().empty())
            subscripted.push_back(dg);
      // shortcut: a record dummy from 1 over ALLOCATABLE or POINTER records is taken to match them, as before this
      // pass. Their bounds are known only after the pointer passes, which run on the flattened members.
      if (records && boundsSetLater(storage)) {
        auto const own = declaredBounds(decl, rank);
        if (subscripted.empty() || (own && llvm::all_of(*own, [](const Bound& bound) { return bound.constant == 1; })))
          continue;
        decl.emitError("hlfir-rebase-inlined-dummies: the dummy ``")
            << decl.getUniqName() << "`` has lower bounds of its own over the ALLOCATABLE or POINTER records ``"
            << storage.getUniqName() << "``, which is unsupported";
        signalPassFailure();
        return;
      }
      if (!subscripted.empty()) {
        auto const own = declaredBounds(decl, rank);
        auto const actual = storageBounds(storage, rank, decl);
        if (!own || !actual) {
          decl.emitError("hlfir-rebase-inlined-dummies: the lower bounds of the dummy ``")
              << decl.getUniqName() << "`` or of its actual ``" << storage.getUniqName()
              << "`` cannot be stated, which is unsupported";
          signalPassFailure();
          return;
        }
        if (*own != *actual)
          for (auto dg : subscripted) rebase(dg, *own, *actual);
      }
      decl->setAttr(kRebasedDummyAttr, mlir::UnitAttr::get(decl.getContext()));
    }
  }

 private:
  bool records;

  /// The bounds ``decl`` states itself, 1 without a statement.
  static std::optional<Bounds> declaredBounds(hlfir::DeclareOp decl, int rank) {
    Bounds bounds;
    if (auto const lbs = shiftLowerBounds(decl.getShape()))
      for (mlir::Value const lb : *lbs) bounds.push_back(Bound::of(lb));
    else
      bounds.assign(rank, Bound::of(1));
    if (static_cast<int>(bounds.size()) != rank) return std::nullopt;
    return bounds;
  }

  /// The bounds the memlets of ``storage`` subtract, null when no value states them.  ALLOCATE and pointer association
  /// set them after the declare, and the bridge keeps them in the offset symbols: so does this.
  static std::optional<Bounds> storageBounds(hlfir::DeclareOp storage, int rank, hlfir::DeclareOp user) {
    if (auto hint = storage->getAttrOfType<mlir::ArrayAttr>(kLbHintAttr)) {
      Bounds bounds;
      for (auto attr : hint) {
        int64_t value = 0;
        if (mlir::cast<mlir::StringAttr>(attr).getValue().getAsInteger(10, value)) return std::nullopt;
        bounds.push_back(Bound::of(value));
      }
      if (static_cast<int>(bounds.size()) != rank) return std::nullopt;
      return bounds;
    }
    if (!boundsSetLater(storage)) return declaredBounds(storage, rank);
    auto const ref = mlir::dyn_cast<fir::ReferenceType>(storage.getResult(0).getType());
    if (!ref || !mlir::isa<fir::BaseBoxType>(ref.getEleTy())) return std::nullopt;
    mlir::OpBuilder b(user);
    auto const loc = user.getLoc();
    auto box = b.create<fir::LoadOp>(loc, storage.getResult(0));
    Bounds bounds;
    for (int d = 0; d < rank; ++d) {
      auto dim = b.create<mlir::arith::ConstantOp>(loc, b.getIndexType(), b.getIndexAttr(d));
      auto dims = b.create<fir::BoxDimsOp>(loc, b.getIndexType(), b.getIndexType(), b.getIndexType(), box, dim);
      dims->setAttr(kStorageLowerBoundAttr, b.getUnitAttr());
      bounds.push_back({std::nullopt, dims.getResult(0)});
    }
    return bounds;
  }

  static void rebase(hlfir::DesignateOp dg, const Bounds& own, const Bounds& actual) {
    llvm::SmallVector<mlir::Value, 12> indices(dg.getIndices());
    auto const triplets = dg.getIsTriplet();
    size_t at = 0;
    for (size_t d = 0; d < own.size() && at < indices.size(); ++d) {
      bool const triplet = d < triplets.size() && triplets[d];
      size_t const width = triplet ? 3 : 1;
      // A whole ``:`` reads its start from the descriptor, and stands for the whole dimension under either name.
      if (!(own[d] == actual[d]) && !(triplet && indices[at].getDefiningOp<fir::BoxDimsOp>())) {
        indices[at] = moved(dg, indices[at], own[d], actual[d]);
        if (triplet) indices[at + 1] = moved(dg, indices[at + 1], own[d], actual[d]);
      }
      at += width;
    }
    dg.getIndicesMutable().assign(indices);
  }

  /// ``index - own + actual``.
  static mlir::Value moved(hlfir::DesignateOp dg, mlir::Value index, const Bound& own, const Bound& actual) {
    mlir::OpBuilder b(dg);
    auto const loc = dg.getLoc();
    auto constant = [&](int64_t c) -> mlir::Value {
      return b.create<mlir::arith::ConstantOp>(loc, b.getIndexType(), b.getIndexAttr(c));
    };
    auto value = [&](const Bound& bound) {
      return bound.constant ? constant(*bound.constant) : toIndexValue(b, loc, bound.value);
    };
    if (Bound::of(index) == own) return value(actual);
    if (own.constant && actual.constant) {
      int64_t const shift = *actual.constant - *own.constant;
      if (auto const c = traceConstInt(index)) return constant(*c + shift);
      return b.create<mlir::arith::AddIOp>(loc, toIndexValue(b, loc, index), constant(shift));
    }
    mlir::Value const position = b.create<mlir::arith::SubIOp>(loc, toIndexValue(b, loc, index), value(own));
    return b.create<mlir::arith::AddIOp>(loc, position, value(actual));
  }
};

}  // namespace

std::unique_ptr<mlir::Pass> createRebaseInlinedDummiesPass(bool records) {
  return std::make_unique<RebaseInlinedDummiesPass>(records);
}

}  // namespace hlfir_bridge
