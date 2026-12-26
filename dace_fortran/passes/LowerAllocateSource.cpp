// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// Rewrites ALLOCATE(x, SOURCE=y) into the IR of ALLOCATE(x(lb:ub)); x = y.

#include <optional>

#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "passes/PassUtils.h"
#include "passes/Passes.h"

namespace hlfir_bridge {

namespace {

/// The source's extent of ``dim`` when built from a fir.shape, else null.  The SetBounds bound is the same value read
/// back through fir.box_dims, which the bridge does not trace to a symbol.
mlir::Value declaredExtent(mlir::Value source, unsigned dim) {
  mlir::Value shape;
  if (auto embox = source.getDefiningOp<fir::EmboxOp>())
    shape = embox.getShape();
  else if (auto decl = source.getDefiningOp<hlfir::DeclareOp>())
    shape = decl.getShape();
  auto shapeOp = shape ? shape.getDefiningOp<fir::ShapeOp>() : fir::ShapeOp{};
  return shapeOp && dim < shapeOp.getExtents().size() ? shapeOp.getExtents()[dim] : mlir::Value{};
}

/// ``lb`` as a literal: itself, or when it reads the lower bound of an allocatable, the one every ALLOCATE of it
/// gives (1 for ``fir.shape``).  nullopt when a bound is no literal or two sites disagree.
std::optional<int64_t> allocatedLowerBound(mlir::Value lb) {
  if (std::optional<int64_t> const c = foldConstIntMinimal(lb)) return c;
  auto dims = peelFirConverts(lb).getDefiningOp<fir::BoxDimsOp>();
  if (!dims || peelFirConverts(lb) != dims.getResult(0)) return std::nullopt;
  std::optional<int64_t> const dim = foldConstIntMinimal(dims.getDim());
  auto load = dims.getVal().getDefiningOp<fir::LoadOp>();
  auto decl = load ? load.getMemref().getDefiningOp<hlfir::DeclareOp>() : hlfir::DeclareOp{};
  auto module = decl ? decl->getParentOfType<mlir::ModuleOp>() : mlir::ModuleOp{};
  if (!dim || !module) return std::nullopt;
  std::string const name = (decl.getUniqName().getValue() + ".alloc").str();
  std::optional<int64_t> found;
  bool agree = true;
  module.walk([&](fir::AllocMemOp alloc) {
    auto uniq = alloc.getUniqName();
    if (!uniq || *uniq != name) return;
    std::optional<int64_t> bound;
    for (mlir::Operation* user : alloc->getUsers()) {
      auto embox = mlir::dyn_cast<fir::EmboxOp>(user);
      mlir::Operation* shape = embox && embox.getShape() ? embox.getShape().getDefiningOp() : nullptr;
      if (mlir::isa_and_nonnull<fir::ShapeOp>(shape)) bound = 1;
      if (auto ss = mlir::dyn_cast_or_null<fir::ShapeShiftOp>(shape))
        if (2 * *dim < ss.getPairs().size()) bound = foldConstIntMinimal(ss.getPairs()[2 * *dim]);
    }
    agree = agree && bound && (!found || *found == *bound);
    found = bound;
  });
  return agree ? found : std::nullopt;
}

llvm::StringRef calleeName(fir::CallOp call) {
  auto callee = call.getCallee();
  return callee ? callee->getRootReference().getValue() : llvm::StringRef{};
}

/// Erase a runtime call, replacing its status results with success.
void replaceWithSuccess(mlir::OpBuilder& b, fir::CallOp call) {
  for (mlir::Value res : call.getResults())
    res.replaceAllUsesWith(b.create<mlir::arith::ConstantOp>(call.getLoc(), b.getIntegerAttr(res.getType(), 0)));
  call.erase();
}

struct LowerAllocateSourcePass
    : public mlir::PassWrapper<LowerAllocateSourcePass, mlir::OperationPass<mlir::ModuleOp>> {
  // NOLINTNEXTLINE(misc-const-correctness): 'id' is defined by the LLVM MLIR_DEFINE_*_TYPE_ID macro.
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerAllocateSourcePass)

  llvm::StringRef getArgument() const final { return "hlfir-lower-allocate-source"; }
  llvm::StringRef getDescription() const final {
    return "Rewrite ALLOCATE(x, SOURCE=y) runtime calls into fir.allocmem + hlfir.assign y to x.";
  }

  void runOnOperation() override {
    llvm::SmallVector<fir::CallOp, 8> sources;
    getOperation().walk([&](fir::CallOp call) {
      if (calleeName(call) == "_FortranAAllocatableAllocateSource") sources.push_back(call);
    });
    // What cannot be modeled stays for the bridge to refuse if reached.
    for (fir::CallOp call : sources) lower(call);
  }

  // ``ALLOCATE(x, SOURCE=y)`` of a scalar: ``x`` gets a fresh scalar, then ``x = y``.
  static void lowerScalar(fir::CallOp call, mlir::Value boxRef, mlir::Value source, fir::BoxType boxTy,
                          fir::HeapType heapTy) {
    auto decl = boxRef.getDefiningOp<hlfir::DeclareOp>();
    if (!decl) return;
    mlir::OpBuilder b(call);
    mlir::Location const loc = call.getLoc();
    mlir::Value const heap =
        b.create<fir::AllocMemOp>(loc, heapTy.getEleTy(), (decl.getUniqName().getValue() + ".alloc").str(),
                                  mlir::ValueRange{}, mlir::ValueRange{});
    b.create<fir::StoreOp>(loc, b.create<fir::EmboxOp>(loc, boxTy, heap), boxRef);
    b.create<hlfir::AssignOp>(loc, source, boxRef, /*realloc=*/true);
    replaceWithSuccess(b, call);
  }

  static void lower(fir::CallOp call) {
    mlir::Value const boxRef = peelFirConverts(call.getArgs()[0]);
    mlir::Value const source = peelFirConverts(call.getArgs()[1]);
    auto boxTy = mlir::dyn_cast<fir::BoxType>(fir::dyn_cast_ptrEleTy(boxRef.getType()));
    auto heapTy = boxTy ? mlir::dyn_cast<fir::HeapType>(boxTy.getEleTy()) : fir::HeapType{};
    if (!heapTy) {
      llvm::errs() << "hlfir-lower-allocate-source: ALLOCATE(..., SOURCE=...) of a polymorphic allocatable keeps its "
                      "runtime call\n";
      return;
    }
    auto seqTy = mlir::dyn_cast<fir::SequenceType>(heapTy.getEleTy());
    if (!seqTy) return lowerScalar(call, boxRef, source, boxTy, heapTy);

    // The SetBounds calls on this descriptor before the AllocateSource, one per dim.
    unsigned const rank = seqTy.getDimension();
    llvm::SmallVector<fir::CallOp, 4> setBounds(rank);
    for (mlir::Operation* op = call->getPrevNode(); op; op = op->getPrevNode()) {
      auto sb = mlir::dyn_cast<fir::CallOp>(op);
      if (!sb || calleeName(sb) != "_FortranAAllocatableSetBounds" || peelFirConverts(sb.getArgs()[0]) != boxRef)
        continue;
      std::optional<int64_t> const dim = foldConstIntMinimal(sb.getArgs()[1]);
      if (!dim || *dim < 0 || *dim >= rank || setBounds[*dim]) continue;
      setBounds[*dim] = sb;
    }
    // Every dim needs its SetBounds and a lower bound the bridge can name, checked before any op is created.
    llvm::SmallVector<int64_t, 4> lowBounds;
    for (fir::CallOp sb : setBounds) {
      std::optional<int64_t> const low = sb ? allocatedLowerBound(sb.getArgs()[2]) : std::nullopt;
      if (!low) return;
      lowBounds.push_back(*low);
    }
    // ``<decl>.alloc``, as flang names a plain ALLOCATE's allocmem: the bridge finds a variable's ALLOCATEs by it.
    auto decl = boxRef.getDefiningOp<hlfir::DeclareOp>();
    if (!decl) return;
    mlir::OpBuilder b(call);
    mlir::Location const loc = call.getLoc();
    mlir::Type const idx = b.getIndexType();
    llvm::SmallVector<mlir::Value, 4> extents, lowers;
    bool unitLowers = true;
    // Extent: the source's declared one, else ub - lb + 1.
    for (unsigned dim = 0; dim < rank; ++dim) {
      fir::CallOp sb = setBounds[dim];  // NOLINT(misc-const-correctness): getArgs is non-const
      bool const unit = lowBounds[dim] == 1;
      unitLowers = unitLowers && unit;
      mlir::Value lb;
      if (!unit) lb = b.create<mlir::arith::ConstantIndexOp>(loc, lowBounds[dim]);
      mlir::Value extent = declaredExtent(source, dim);
      if (!extent) {
        mlir::Value const ub = b.create<fir::ConvertOp>(loc, idx, sb.getArgs()[3]);
        extent = ub;
        if (!unit)
          extent = b.create<mlir::arith::AddIOp>(loc, b.create<mlir::arith::SubIOp>(loc, ub, lb),
                                                 b.create<mlir::arith::ConstantIndexOp>(loc, 1));
      }
      extents.push_back(extent);
      lowers.push_back(lb);
    }
    llvm::SmallVector<mlir::Value, 4> dynamicExtents;
    for (unsigned dim = 0; dim < rank; ++dim)
      if (seqTy.getShape()[dim] == fir::SequenceType::getUnknownExtent()) dynamicExtents.push_back(extents[dim]);
    mlir::Value const heap = b.create<fir::AllocMemOp>(loc, seqTy, (decl.getUniqName().getValue() + ".alloc").str(),
                                                       mlir::ValueRange{}, dynamicExtents);
    llvm::SmallVector<mlir::Value, 8> pairs;
    for (unsigned dim = 0; dim < rank && !unitLowers; ++dim)
      pairs.append(
          {lowers[dim] ? lowers[dim] : mlir::Value(b.create<mlir::arith::ConstantIndexOp>(loc, 1)), extents[dim]});
    mlir::Value shape;
    if (unitLowers)
      shape = b.create<fir::ShapeOp>(loc, extents);
    else
      shape = b.create<fir::ShapeShiftOp>(loc, fir::ShapeShiftType::get(b.getContext(), rank), pairs);
    mlir::Value const box = b.create<fir::EmboxOp>(loc, boxTy, heap, shape);
    b.create<fir::StoreOp>(loc, box, boxRef);
    b.create<hlfir::AssignOp>(loc, source, boxRef, /*realloc=*/true);

    replaceWithSuccess(b, call);
    for (fir::CallOp sb : setBounds) sb.erase();
  }
};

}  // namespace

std::unique_ptr<mlir::Pass> createLowerAllocateSourcePass() { return std::make_unique<LowerAllocateSourcePass>(); }

}  // namespace hlfir_bridge
