// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// Lowers hlfir.eval_in_mem to an alloca, the inlined body and reads of the buffer.

#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm_compat.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Pass/Pass.h"
#include "passes/Passes.h"
#include "passes/lower_bounds.h"

namespace hlfir_bridge {

namespace {

/// Erase the ``hlfir.destroy`` users of an expression that is being replaced by a variable.
void eraseDestroys(mlir::Value expr) {
  for (auto* user : llvm::make_early_inc_range(expr.getUsers()))
    if (auto d = mlir::dyn_cast<hlfir::DestroyOp>(user)) d.erase();
}

struct UnwrapEvalInMemPass : public mlir::PassWrapper<UnwrapEvalInMemPass, mlir::OperationPass<mlir::ModuleOp>> {
  // NOLINTNEXTLINE(misc-const-correctness): 'id' is defined by the LLVM MLIR_DEFINE_*_TYPE_ID macro.
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(UnwrapEvalInMemPass)

  llvm::StringRef getArgument() const final { return "hlfir-unwrap-eval-in-mem"; }
  llvm::StringRef getDescription() const final {
    return "Lower hlfir.eval_in_mem to fir.alloca + body + reads so the "
           "bridge's existing emitter handles array-valued expression "
           "results without going through flang's broader bufferize-hlfir.";
  }

  /// Result #0 of the declare behind ``v`` (through converts), null when there is none.
  static mlir::Value traceToDeclareResult(mlir::Value v) {
    for (int i = 0; i < 4 && v; ++i) {
      auto* def = v.getDefiningOp();
      if (!def) return {};
      if (auto cv = mlir::dyn_cast<fir::ConvertOp>(def)) {
        v = cv.getValue();
        continue;
      }
      if (auto dc = mlir::dyn_cast<hlfir::DeclareOp>(def)) return dc.getResult(0);
      return {};
    }
    return {};
  }

  /// Point the element reads of a result buffer, subscripted from 1, at ``source``: the callee's result variable,
  /// which may have other lower bounds.
  static bool rebaseElements(mlir::Value buffer, mlir::Value source) {
    llvm::SmallVector<hlfir::DesignateOp, 4> reads;
    for (auto* user : buffer.getUsers())
      if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(user)) reads.push_back(dg);
    for (auto dg : reads) {
      bool const section = llvm::is_contained(dg.getIsTriplet(), true);
      if (section || dg.getComponent()) {
        auto const lbs = shiftLowerBounds(source.getDefiningOp<hlfir::DeclareOp>().getShape());
        if (lbs && llvm::any_of(*lbs, [](mlir::Value lb) { return foldConstIntMinimal(lb) != 1; })) return false;
        continue;
      }
      mlir::OpBuilder b(dg);
      auto const subs = subscriptsAt(b, dg.getLoc(), source, dg.getIndices());
      dg.getIndicesMutable().assign(subs);
    }
    return true;
  }

  /// When the body ends in ``load(r); save_result to buf`` (the inlined callee's result declare), use ``r`` in place
  /// of the buffer.  Otherwise splice the body into a fresh alloca, which still needs bridge ``fir.save_result``
  /// support.
  static void rewriteOne(hlfir::EvaluateInMemoryOp op, unsigned& counter) {
    auto& body = op.getBody();
    if (body.empty()) return;
    auto* entry = &body.front();
    if (entry->getNumArguments() != 1) return;

    auto bufArg = entry->getArgument(0);
    auto bufRefTy = mlir::dyn_cast<fir::ReferenceType>(bufArg.getType());
    if (!bufRefTy) return;
    auto arrTy = mlir::dyn_cast<fir::SequenceType>(bufRefTy.getEleTy());
    if (!arrTy) return;

    fir::SaveResultOp finalSave;
    for (auto& innerOp : *entry) {
      if (auto sr = mlir::dyn_cast<fir::SaveResultOp>(innerOp)) {
        finalSave = sr;
        break;
      }
    }
    mlir::Value srcDeclareBox{};
    fir::LoadOp srcLoad{};
    if (finalSave) {
      if (auto* def = finalSave.getValue().getDefiningOp()) {
        if (auto ld = mlir::dyn_cast<fir::LoadOp>(def)) {
          srcLoad = ld;
          srcDeclareBox = traceToDeclareResult(ld.getMemref());
        }
      }
    }

    mlir::OpBuilder builder(op);
    mlir::IRMapping mapper;

    if (srcDeclareBox) {
      // Splice everything but the load and save_result.
      mapper.map(bufArg, srcDeclareBox);
      for (auto& innerOp : *entry) {
        if (innerOp.hasTrait<mlir::OpTrait::IsTerminator>()) continue;
        if (&innerOp == finalSave.getOperation()) continue;
        if (srcLoad && &innerOp == srcLoad.getOperation()) continue;
        builder.clone(innerOp, mapper);
      }
      auto cloned = mapper.lookupOrDefault(srcDeclareBox);
      eraseDestroys(op.getResult());

      // ``hlfir.apply`` requires an expr operand, so read the element from the source array instead.
      llvm::SmallVector<hlfir::ApplyOp, 4> applies;
      for (auto* user : op.getResult().getUsers())
        if (auto a = mlir::dyn_cast<hlfir::ApplyOp>(user)) applies.push_back(a);
      for (auto a : applies) {
        mlir::OpBuilder ab(a);
        auto elemTy = a.getResult().getType();
        auto eltRefTy = fir::ReferenceType::get(elemTy);
        auto designate = ab.create<hlfir::DesignateOp>(a.getLoc(), eltRefTy, /*memref=*/cloned,
                                                       /*indices=*/subscriptsAt(ab, a.getLoc(), cloned, a.getIndices()),
                                                       /*typeparams=*/mlir::ValueRange{},
                                                       /*fortran_attrs=*/fir::FortranVariableFlagsAttr{});
        auto loaded = ab.create<fir::LoadOp>(a.getLoc(), designate.getResult());
        a.getResult().replaceAllUsesWith(loaded.getResult());
        a.erase();
      }

      op.getResult().replaceAllUsesWith(cloned);
      op.erase();
      ++counter;  // keeps the fallback path's names stable
      return;
    }

    auto loc = op.getLoc();
    auto alloca = builder.create<fir::AllocaOp>(loc, arrTy);
    std::string const name = "_eval_in_mem_" + std::to_string(counter++);
    auto refTy = fir::ReferenceType::get(arrTy);
    auto declare = hlfir_bridge::createDeclare(builder, loc,
                                               /*resultType0=*/refTy,
                                               /*resultType1=*/refTy,
                                               /*memref=*/alloca.getResult(),
                                               /*shape=*/op.getShape(),
                                               /*typeparams=*/op.getTypeparams(),
                                               /*uniqName=*/builder.getStringAttr(name));

    mapper.map(bufArg, declare.getResult(0));
    for (auto& innerOp : *entry)
      if (!innerOp.hasTrait<mlir::OpTrait::IsTerminator>()) builder.clone(innerOp, mapper);
    eraseDestroys(op.getResult());
    op.getResult().replaceAllUsesWith(declare.getResult(0));
    op.erase();
  }

  /// flang returns a derived type by value through a ``.result`` alloca + ``hlfir.as_expr`` (no eval_in_mem).  After
  /// inlining, use the callee's result declare instead and drop the buffer, so that the assignment is a plain
  /// whole-struct copy that flatten-structs splits per member.
  static mlir::LogicalResult rewriteResultBuffers(mlir::ModuleOp module) {
    llvm::SmallVector<fir::AllocaOp, 8> bufs;
    module.walk([&](fir::AllocaOp op) {
      auto bn = op.getBindcName();
      if (bn && bn.value() == ".result") bufs.push_back(op);
    });
    for (auto buf : bufs) {
      // The save_result may target the alloca or either declare result.
      hlfir::DeclareOp bufDecl;
      fir::SaveResultOp save;
      for (auto* u : buf.getResult().getUsers()) {
        if (auto d = mlir::dyn_cast<hlfir::DeclareOp>(u)) bufDecl = d;
        if (auto sr = mlir::dyn_cast<fir::SaveResultOp>(u)) save = sr;
      }
      if (!save && bufDecl) {
        for (auto* u : bufDecl.getResult(0).getUsers())
          if (auto sr = mlir::dyn_cast<fir::SaveResultOp>(u)) save = sr;
        if (!save)
          for (auto* u : bufDecl.getResult(1).getUsers())
            if (auto sr = mlir::dyn_cast<fir::SaveResultOp>(u)) save = sr;
      }
      if (!save) continue;

      auto load = mlir::dyn_cast_or_null<fir::LoadOp>(save.getValue().getDefiningOp());
      if (!load) continue;
      auto srcDecl = traceToDeclareResult(load.getMemref());
      if (!srcDecl) continue;

      if (bufDecl) {
        // Drop the as_expr wrappers: the bridge's expr-typed assign does not flatten to members.
        llvm::SmallVector<hlfir::AsExprOp, 2> asExprs;
        for (auto* u : bufDecl.getResult(0).getUsers())
          if (auto ae = mlir::dyn_cast<hlfir::AsExprOp>(u)) asExprs.push_back(ae);
        for (auto ae : asExprs) {
          eraseDestroys(ae.getResult());
          ae.getResult().replaceAllUsesWith(srcDecl);
          ae.erase();
        }
        for (mlir::Value buffer : bufDecl->getResults())
          if (!rebaseElements(buffer, srcDecl))
            return bufDecl.emitError("hlfir-unwrap-eval-in-mem: a section or component of an array result with a ")
                   << "lower bound other than 1 (``" << srcDecl.getDefiningOp<hlfir::DeclareOp>().getUniqName()
                   << "``) is not supported";
        bufDecl.getResult(0).replaceAllUsesWith(srcDecl);
        if (!bufDecl.getResult(1).use_empty()) bufDecl.getResult(1).replaceAllUsesWith(srcDecl);
        bufDecl.erase();
      }

      save.erase();
      if (load.getResult().use_empty()) load.erase();

      if (buf.getResult().use_empty()) buf.erase();
    }
    return mlir::success();
  }

  void runOnOperation() override {
    auto module = getOperation();

    // The counter is per function, names are function-local.
    for (auto func : module.getOps<mlir::func::FuncOp>()) {
      unsigned counter = 0;
      llvm::SmallVector<hlfir::EvaluateInMemoryOp, 4> ops;
      func.walk([&](hlfir::EvaluateInMemoryOp op) { ops.push_back(op); });
      for (auto op : ops) rewriteOne(op, counter);
    }

    // After the above, which may expose a save_result.
    if (mlir::failed(rewriteResultBuffers(module))) signalPassFailure();
  }
};

}  // anonymous namespace

std::unique_ptr<mlir::Pass> createUnwrapEvalInMemPass() { return std::make_unique<UnwrapEvalInMemPass>(); }

}  // namespace hlfir_bridge
