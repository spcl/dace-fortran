// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// Passes struct arguments of external calls as separate members; runs before hlfir-flatten-structs.
// Supports structs of scalar members.

#include <algorithm>
#include <string>

#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringSet.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "passes/Passes.h"

namespace hlfir_bridge {

namespace {

/// A simple scalar type the marshalling handles (matches the dtypes the
/// flatten pass and ``extract_vars`` agree on).
bool isScalarMember(mlir::Type t) {
  if (t.isF32() || t.isF64()) return true;
  if (t.isInteger(8) || t.isInteger(16) || t.isInteger(32) || t.isInteger(64)) return true;
  if (mlir::isa<fir::LogicalType>(t)) return true;
  return false;
}

/// Inline contiguous storage: a simple scalar or a static-shape array of one.
bool isInlineFlatMember(mlir::Type t) {
  if (isScalarMember(t)) return true;
  if (auto seq = mlir::dyn_cast<fir::SequenceType>(t)) {
    if (!isScalarMember(seq.getEleTy())) return false;
    return std::all_of(seq.getShape().begin(), seq.getShape().end(),
                       [](auto d) { return d != fir::SequenceType::getUnknownExtent(); });
  }
  return false;
}

/// ``T`` of ``box<heap<T>>`` / ``box<ptr<T>>`` (allocatable / pointer), null for any other type.
mlir::Type boxTarget(mlir::Type t) {
  auto box = mlir::dyn_cast<fir::BoxType>(t);
  if (!box) return {};
  if (auto heap = mlir::dyn_cast<fir::HeapType>(box.getEleTy())) return heap.getEleTy();
  if (auto ptr = mlir::dyn_cast<fir::PointerType>(box.getEleTy())) return ptr.getEleTy();
  return {};
}

/// The array type behind a box, also without ``heap`` / ``ptr``. Any rank and dynamic extents: the data pointer is
/// read at runtime.
fir::SequenceType boxedSequence(mlir::Type t) {
  auto box = mlir::dyn_cast<fir::BoxType>(t);
  if (!box) return {};
  mlir::Type const target = boxTarget(t);
  return mlir::dyn_cast<fir::SequenceType>(target ? target : box.getEleTy());
}

bool isBoxOfScalarArray(mlir::Type t) {
  auto seq = boxedSequence(t);
  return seq && isScalarMember(seq.getEleTy());
}

/// A non-empty record of simple scalars, the element of a value-record array.
bool isScalarRecord(fir::RecordType rec) {
  if (rec.getTypeList().empty()) return false;
  return std::all_of(rec.getTypeList().begin(), rec.getTypeList().end(),
                     [](const auto& p) { return isScalarMember(p.second); });
}

/// A box of an array of value records (ICON ``primal_normal_cell(:,:,:)`` of ``t_tangent_vectors{v1, v2}``). The
/// flatten pass splits it into one SoA companion per field and ``bind_c_shim`` emits one C slot per field, so one leaf
/// per field keeps both ABIs equal.
bool isBoxOfScalarRecordArray(mlir::Type t) {
  auto seq = boxedSequence(t);
  if (!seq) return false;
  auto rec = mlir::dyn_cast<fir::RecordType>(seq.getEleTy());
  return rec && isScalarRecord(rec);
}

/// ``isInlineFlatMember``, a box of a scalar or value-record array, or a record of such members.
bool isRecursiveInlineFlatMember(mlir::Type t) {
  if (isInlineFlatMember(t)) return true;
  if (isBoxOfScalarArray(t)) return true;
  if (isBoxOfScalarRecordArray(t)) return true;
  if (auto rec = mlir::dyn_cast<fir::RecordType>(t)) {
    if (rec.getTypeList().empty()) return false;
    return std::all_of(rec.getTypeList().begin(), rec.getTypeList().end(),
                       [](const auto& p) { return isRecursiveInlineFlatMember(p.second); });
  }
  return false;
}

/// A scalar pointer / allocatable to a record: a handle to a linked structure (ICON's halo-exchange
/// ``comm_pat_c``). It has no SoA image, so no leaf is emitted and ``handleMemberDataUsed`` rejects a callee that reads
/// it.
bool isPointerToRecordHandle(mlir::Type t) {
  mlir::Type const target = boxTarget(t);
  return target && mlir::isa<fir::RecordType>(target);
}

/// Every member is marshalable or a skippable handle, and at least one is marshalable.
bool allRecursiveInlineFlatMembers(fir::RecordType rec) {
  if (rec.getTypeList().empty()) return false;
  bool anyMarshalable = false;
  for (auto& p : rec.getTypeList()) {
    if (isRecursiveInlineFlatMember(p.second))
      anyMarshalable = true;
    else if (!isPointerToRecordHandle(p.second))
      return false;
  }
  return anyMarshalable;
}

/// The marshalable record a reference type points at, or null.
fir::RecordType scalarStructPointee(mlir::Type argTy) {
  auto ref = mlir::dyn_cast<fir::ReferenceType>(argTy);
  if (!ref) return {};
  auto rec = mlir::dyn_cast<fir::RecordType>(ref.getEleTy());
  if (rec && allRecursiveInlineFlatMembers(rec)) return rec;
  return {};
}

struct MarshalExternalStructsPass
    : public mlir::PassWrapper<MarshalExternalStructsPass, mlir::OperationPass<mlir::ModuleOp>> {
  // NOLINTNEXTLINE(misc-const-correctness): 'id' is defined by the LLVM MLIR_DEFINE_*_TYPE_ID macro.
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MarshalExternalStructsPass)

  llvm::StringRef getArgument() const final { return "hlfir-marshal-external-structs"; }
  llvm::StringRef getDescription() const final {
    return "Expand struct arguments of registered external calls to per-member "
           "arguments (deep-copy SoA<->AoS marshalling); tags the callee with "
           "the member grouping for the binding emitter.";
  }

  void runOnOperation() override {
    mlir::ModuleOp module = getOperation();

    llvm::StringSet<> externals;
    if (auto a = module->getAttrOfType<mlir::ArrayAttr>("hlfir.external_symbols"))
      for (auto e : a)
        if (auto s = mlir::dyn_cast<mlir::StringAttr>(e)) externals.insert(s.getValue());
    if (externals.empty()) return;  // nothing registered -> no-op

    // As ``externalize_symbols``: the exact symbol (``bind(c)``) or a flang-mangled one ending in ``P<name>``.
    auto matchesRegistered = [&](llvm::StringRef sym) {
      return std::any_of(externals.begin(), externals.end(), [&](const auto& kv) {
        llvm::StringRef const n = kv.getKey();
        return sym == n || sym.ends_with(("P" + n).str());
      });
    };

    llvm::SmallVector<mlir::func::FuncOp, 4> targets;
    module.walk([&](mlir::func::FuncOp f) {
      if (!f.isDeclaration() || !matchesRegistered(f.getSymName())) return;
      for (mlir::Type const t : f.getArgumentTypes())
        if (scalarStructPointee(t)) {
          targets.push_back(f);
          break;
        }
    });
    for (auto f : targets) marshal(f, module);
  }

  /// One argument of an expanded struct: ``path`` names the components from the struct down (``["ip", "u"]``) and
  /// ``type`` is the leaf member's type. A value-record-array field leaf (``recordField``) ends its path with
  /// ``[member, field]`` and ``type`` is the box member's type.
  struct ExpandedLeaf {
    llvm::SmallVector<mlir::StringAttr, 2> path;
    mlir::Type type;
    bool recordField = false;
    mlir::Type recordFieldScalar;  // the callee's argument type, iff ``recordField``
    unsigned recordArrayRank = 0;  // element rank of the box array, iff ``recordField``
  };

  /// Append the leaves of ``rec``, walking nested records and prefixing each path with ``prefix``.
  static void enumerateLeaves(fir::RecordType rec, mlir::MLIRContext* ctx, llvm::ArrayRef<mlir::StringAttr> prefix,
                              llvm::SmallVectorImpl<ExpandedLeaf>& leaves) {
    for (auto& p : rec.getTypeList()) {
      auto name = mlir::StringAttr::get(ctx, p.first);
      if (isPointerToRecordHandle(p.second)) continue;
      if (isBoxOfScalarRecordArray(p.second)) {
        auto seq = boxedSequence(p.second);
        auto elemRec = mlir::cast<fir::RecordType>(seq.getEleTy());
        for (auto& f : elemRec.getTypeList()) {
          ExpandedLeaf leaf;
          leaf.path.append(prefix.begin(), prefix.end());
          leaf.path.push_back(name);
          leaf.path.push_back(mlir::StringAttr::get(ctx, f.first));
          leaf.type = p.second;
          leaf.recordField = true;
          leaf.recordFieldScalar = f.second;
          leaf.recordArrayRank = seq.getShape().size();
          leaves.push_back(std::move(leaf));
        }
        continue;
      }
      if (auto nested = mlir::dyn_cast<fir::RecordType>(p.second)) {
        llvm::SmallVector<mlir::StringAttr, 4> next(prefix.begin(), prefix.end());
        next.push_back(name);
        enumerateLeaves(nested, ctx, next, leaves);
        continue;
      }
      ExpandedLeaf leaf;
      leaf.path.append(prefix.begin(), prefix.end());
      leaf.path.push_back(name);
      leaf.type = p.second;
      leaves.push_back(std::move(leaf));
    }
  }

  /// The first handle member of ``structRec`` whose pointee's data is accessed in ``module`` (a component designate
  /// behind the handle selector), or empty if every handle only passes its pointer value on.
  static std::string handleMemberDataUsed(fir::RecordType structRec, mlir::ModuleOp module) {
    llvm::StringSet<> handleNames;
    for (auto& p : structRec.getTypeList())
      if (isPointerToRecordHandle(p.second)) handleNames.insert(p.first);
    if (handleNames.empty()) return {};

    // Peel loads, box_addr and element designates down to the producing component designate.
    auto peel = [](mlir::Value v) -> mlir::Value {
      for (int i = 0; i < 16 && v; ++i) {
        auto* d = v.getDefiningOp();
        if (!d) break;
        if (auto ld = mlir::dyn_cast<fir::LoadOp>(d)) {
          v = ld.getMemref();
          continue;
        }
        if (auto ba = mlir::dyn_cast<fir::BoxAddrOp>(d)) {
          v = ba.getVal();
          continue;
        }
        if (auto dg = mlir::dyn_cast<hlfir::DesignateOp>(d)) {
          if (dg.getComponentAttr()) break;
          v = dg.getMemref();
          continue;
        }
        break;
      }
      return v;
    };

    std::string used;
    module.walk([&](hlfir::DesignateOp dg) {
      if (!used.empty()) return;
      if (!dg.getComponentAttr()) return;  // only a component access reads record data
      mlir::Value const base = peel(dg.getMemref());
      auto* bd = base ? base.getDefiningOp() : nullptr;
      auto parent = mlir::dyn_cast_or_null<hlfir::DesignateOp>(bd);
      if (!parent) return;
      auto pc = parent.getComponentAttr();
      if (pc && handleNames.contains(pc.getValue())) used = pc.getValue().str();
    });
    return used;
  }

  /// Rewrite ``fn``'s declaration to take each scalar-struct arg's members
  /// individually, tag the grouping, and expand every call site.
  void marshal(mlir::func::FuncOp fn, mlir::ModuleOp module) {
    auto* ctx = fn.getContext();

    llvm::SmallVector<mlir::Type, 8> newArgTys;
    llvm::SmallVector<int64_t, 8> groups;  // flat [start, count, ...]
    llvm::SmallVector<bool, 8> isStruct;
    llvm::SmallVector<llvm::SmallVector<ExpandedLeaf, 4>, 8> members;
    for (mlir::Type const t : fn.getArgumentTypes()) {
      auto rec = scalarStructPointee(t);
      if (rec) {
        // A skipped handle must be a pure pass-through, else dropping it corrupts the C ABI.
        if (std::string const used = handleMemberDataUsed(rec, module); !used.empty()) {
          fn.emitError() << "hlfir-marshal-external-structs: external '" << fn.getSymName()
                         << "' takes a struct whose pointer-to-record member '" << used
                         << "' has its data read/written -- marshalling a linked-structure "
                            "handle through a runtime pointer is unsupported (recursive record "
                            "flattening not implemented).  Restructure the callee to take the "
                            "member's data as flat arrays, or drop the call.";
          signalPassFailure();
          return;
        }
        auto const start = static_cast<int64_t>(newArgTys.size());
        llvm::SmallVector<ExpandedLeaf, 4> leaves;
        enumerateLeaves(rec, ctx, /*prefix=*/{}, leaves);
        for (auto& leaf : leaves) {
          // Argument types match the operands ``rewriteCall`` builds: a box leaf passes its data pointer.
          if (leaf.recordField)
            newArgTys.push_back(fir::ReferenceType::get(leaf.recordFieldScalar));
          else if (auto box = mlir::dyn_cast<fir::BoxType>(leaf.type))
            newArgTys.push_back(box.getEleTy());
          else
            newArgTys.push_back(fir::ReferenceType::get(leaf.type));
        }
        groups.push_back(start);
        groups.push_back(static_cast<int64_t>(leaves.size()));
        isStruct.push_back(true);
        members.push_back(std::move(leaves));
      } else {
        newArgTys.push_back(t);
        isStruct.push_back(false);
        members.push_back({});
      }
    }
    if (groups.empty()) return;

    fn.setType(mlir::FunctionType::get(ctx, newArgTys, fn.getResultTypes()));
    fn->setAttr("hlfir.aos_marshal_groups", mlir::DenseI64ArrayAttr::get(ctx, groups));

    llvm::SmallVector<fir::CallOp, 4> calls;
    module.walk([&](fir::CallOp c) {
      if (auto callee = c.getCallee())
        if (callee->getLeafReference().getValue() == fn.getSymName()) calls.push_back(c);
    });
    for (auto call : calls) rewriteCall(call, isStruct, members);
  }

  /// ``base{comp}`` typed ``ref<fieldTy>``.
  static mlir::Value componentDesignate(mlir::OpBuilder& b, mlir::Location loc, mlir::Value base, mlir::Type fieldTy,
                                        mlir::StringAttr comp, mlir::Value shape = {}) {
    return b
        .create<hlfir::DesignateOp>(loc, fir::ReferenceType::get(fieldTy), base, /*component=*/comp,
                                    /*component_shape=*/shape, /*indices=*/mlir::ValueRange{},
                                    /*is_triplet=*/b.getDenseBoolArrayAttr({}), /*substring=*/mlir::ValueRange{},
                                    /*complex_part=*/mlir::BoolAttr{}, /*shape=*/shape,
                                    /*typeparams=*/mlir::ValueRange{},
                                    /*fortran_attrs=*/fir::FortranVariableFlagsAttr{})
        .getResult();
  }

  /// Replace each struct operand with one designate chain per leaf.
  static void rewriteCall(fir::CallOp call, llvm::ArrayRef<bool> isStruct,
                          llvm::ArrayRef<llvm::SmallVector<ExpandedLeaf, 4>> members) {
    mlir::OpBuilder b(call);
    auto loc = call.getLoc();
    auto args = call.getArgs();
    llvm::SmallVector<mlir::Value, 8> newOperands;
    for (unsigned i = 0; i < args.size(); ++i) {
      if (i < isStruct.size() && isStruct[i]) {
        mlir::Value const base = args[i];
        auto baseRec = mlir::cast<fir::RecordType>(mlir::cast<fir::ReferenceType>(base.getType()).getEleTy());
        for (auto& leaf : members[i]) {
          mlir::Value cursor = base;
          fir::RecordType cursorRec = baseRec;
          // A value-record field leaf: load the box member, take the all-ones element, then the field. The flat name
          // ``traceToDecl`` composes does not depend on the element indices.
          if (leaf.recordField) {
            for (size_t pi = 0; pi + 1 < leaf.path.size(); ++pi) {
              mlir::StringAttr const comp = leaf.path[pi];
              mlir::Type const nextTy = cursorRec.getType(comp.getValue());
              cursor = componentDesignate(b, loc, cursor, nextTy, comp);
              if (pi + 2 != leaf.path.size()) cursorRec = mlir::cast<fir::RecordType>(nextTy);
            }
            auto elemRec = mlir::cast<fir::RecordType>(boxedSequence(leaf.type).getEleTy());
            auto loaded = b.create<fir::LoadOp>(loc, cursor);
            auto c1 = b.create<mlir::arith::ConstantOp>(loc, b.getIndexType(), b.getIndexAttr(1));
            llvm::SmallVector<mlir::Value, 4> const idxs(leaf.recordArrayRank, c1.getResult());
            auto elemDg = b.create<hlfir::DesignateOp>(loc, fir::ReferenceType::get(elemRec), loaded.getResult(),
                                                       /*indices=*/idxs,
                                                       /*typeparams=*/mlir::ValueRange{},
                                                       /*fortran_attrs=*/fir::FortranVariableFlagsAttr{});
            newOperands.push_back(
                componentDesignate(b, loc, elemDg.getResult(), leaf.recordFieldScalar, leaf.path.back()));
            continue;
          }
          for (size_t pi = 0; pi < leaf.path.size(); ++pi) {
            mlir::StringAttr const comp = leaf.path[pi];
            mlir::Type const nextTy = cursorRec.getType(comp.getValue());
            bool const isLast = (pi == leaf.path.size() - 1);
            // Only a static array leaf needs a shape (the verifier requires it), a box carries its own.
            mlir::Value memShape;
            if (isLast) {
              if (auto seq = mlir::dyn_cast<fir::SequenceType>(nextTy)) {
                llvm::SmallVector<mlir::Value, 4> dims;
                for (auto e : seq.getShape())
                  dims.push_back(b.create<mlir::arith::ConstantOp>(loc, b.getIndexType(), b.getIndexAttr(e)));
                memShape = b.create<fir::ShapeOp>(loc, dims);
              }
            }
            cursor = componentDesignate(b, loc, cursor, nextTy, comp, memShape);
            if (!isLast) cursorRec = mlir::cast<fir::RecordType>(nextTy);
          }
          // A box leaf passes the data pointer of the descriptor.
          if (auto box = mlir::dyn_cast<fir::BoxType>(leaf.type)) {
            auto loaded = b.create<fir::LoadOp>(loc, cursor);
            cursor = b.create<fir::BoxAddrOp>(loc, box.getEleTy(), loaded.getResult()).getResult();
          }
          newOperands.push_back(cursor);
        }
      } else {
        newOperands.push_back(args[i]);
      }
    }
    // A direct call's operands are exactly its arguments, so they can be replaced in place.
    call->setOperands(newOperands);
  }
};

}  // namespace

std::unique_ptr<mlir::Pass> createMarshalExternalStructsPass() {
  return std::make_unique<MarshalExternalStructsPass>();
}

}  // namespace hlfir_bridge
