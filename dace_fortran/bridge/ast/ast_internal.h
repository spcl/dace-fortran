// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// Internal cross-TU decls for HLFIR AST extraction; bodies in ast/*.cpp, public API in ast_helpers.h.
#pragma once

#include "bridge/ast/ast_helpers.h"

namespace hlfir_bridge {

/// Per-dim spec for an ``hlfir.designate``: either a triplet
/// (lo:hi:stride) or a scalar index.  Used by section helpers to walk
/// LHS / RHS uniformly without re-parsing the flat operand list.
struct DesignateDim {
  bool isTriplet;
  std::string lo;           // buildIndexExpr (Fortran 1-based, 0)  --  triplet only
  std::string hi;           // triplet only
  std::string strideExpr;   // empty when stride literal == 1
  int64_t strideConst = 1;  // when strideExpr is empty, the literal stride
  std::string scalarIdx;    // non-triplet only
};

/// Walk a designate's per-dim ``isTriplet`` flags and group its flat
/// index operands accordingly.  Returns ``false`` (and leaves ``out``
/// undefined) when an operand can't be lowered to a string  --  caller
/// must decide whether that's recoverable or a hard error.
bool parseDesignateDims(hlfir::DesignateOp dg, std::vector<DesignateDim>& out);

ASTNode buildAssignNode(hlfir::AssignOp assign);

ASTNode buildCopyNode(hlfir::AssignOp assign);

ASTNode buildLibCallNode(hlfir::AssignOp assign, mlir::Operation* srcOp, std::string_view callee);

// Resolves a (possibly sliced) libcall operand to {DaCe array name, subset string}; empty subset = whole array.
/// The declared lower bound a section of ``name`` through ``dg`` counts from: "1" for a struct member, whose
/// flattened companion starts at 1.
std::string sectionLowerBound(hlfir::DesignateOp dg, const std::string& name, unsigned dim);
/// The same for the whole array ``name`` behind ``memref``: "1", a constant or ``offset_<name>_d<dim>``.
std::string declaredLowerBound(mlir::Value memref, const std::string& name, unsigned dim);
/// The Fortran index of the element at the 1-based position ``position`` of a dim whose lower bound is ``lower``.
std::string positionToIndex(const std::string& position, const std::string& lower);
/// ``LBOUND`` of a local ALLOCATABLE as its ALLOCATE statements set it, "" when it has none.
std::string allocatedLowerBound(mlir::Value array, const std::string& arr, unsigned dim);
/// The 0-based DaCe position of the Fortran index ``expr``.
std::string zeroBasedIndex(const std::string& expr, const std::string& lower);
std::pair<std::string, std::string> resolveDesignateSliceSubset(mlir::Value operand, llvm::StringRef calleeName,
                                                                unsigned argIdx);

/// The ``DIM=`` of ``intrinsic`` over ``array`` as ``n.reduce_axes``.  Throws when it is known only at run time and
/// ``array`` has more than one dim to choose from.
void pushConstantDim(mlir::Value dim, mlir::Value array, ASTNode& n, llvm::StringRef intrinsic);

/// Record a section destination as ``n.target_subset``.  Its designate indices hold (lb, ub, stride) triples, which
/// the element write access captured before would read as one dimension each.
void captureSectionTarget(mlir::Value dest, llvm::StringRef callee, ASTNode& n);

ASTNode buildMemsetNode(hlfir::AssignOp assign);

ASTNode buildReduceNode(hlfir::AssignOp assign, mlir::Operation* redOp, std::string_view wcr,
                        std::string_view identity);

/// hlfir.assign scalar-reduce (sum/product/minval/maxval/any/all, any source shape) -> AST; shared by buildAST and
/// walkSCFBeforeRegion so a do-while body (LiftReductionOperands-hoisted ``_QQred_lift_N`` temp) matches top-level
/// lowering; matched=true iff sd is a recognised reduction op.
std::vector<ASTNode> buildReductionAssignNodes(hlfir::AssignOp assign, mlir::Operation* sd, bool& matched);

std::vector<ASTNode> buildSectionReduceAssign(hlfir::AssignOp assign, hlfir::DesignateOp src, std::string_view pyOp,
                                              std::string_view identity);

std::vector<ASTNode> buildSectionScalarAssign(hlfir::AssignOp assign, hlfir::DesignateOp dst);

std::vector<ASTNode> buildSectionToSectionAssign(hlfir::AssignOp assign, mlir::Value dst);

ASTNode buildSelectCaseChain(fir::SelectCaseOp sel);

std::vector<ASTNode> buildWholeArrayScalarBroadcast(hlfir::AssignOp assign);

/// Scoped indexStack() bindings, popped on destruction.
class IndexBindings {
 public:
  IndexBindings() : depth_(indexStack().size()) {}
  IndexBindings(const IndexBindings&) = delete;
  IndexBindings& operator=(const IndexBindings&) = delete;
  ~IndexBindings() { indexStack().erase(indexStack().begin() + depth_, indexStack().end()); }
  void bind(mlir::Value arg, std::string name) { indexStack().emplace_back(arg, std::move(name)); }
  /// Binds ``body``'s block args to the names of ``apply``'s indices.
  void bindApply(hlfir::ApplyOp apply, mlir::Block& body);
  /// Binds ``body``'s block args to ``<prefix>0``, ``<prefix>1``, ... and returns those names.
  std::vector<std::string> bindIterators(mlir::Block& body, const std::string& prefix);

 private:
  size_t depth_;
};

/// The value ``body``'s hlfir.yield_element yields, or null.
mlir::Value yieldedElement(mlir::Block& body);

struct ReductionSpec {
  llvm::StringRef op;
  llvm::StringRef wcr;       // DaCe wcr lambda
  llvm::StringRef identity;  // float-typed default
  llvm::StringRef pyOp;      // operator of the loop form
  bool logical;              // ANY / ALL
};
/// The reduction an hlfir op performs, or null.
const ReductionSpec* reductionSpec(llvm::StringRef opName);

/// ``a <pyOp> b``: call form for min/max, infix otherwise.
inline std::string applyPyOp(llvm::StringRef pyOp, const std::string& a, const std::string& b) {
  if (pyOp == "min" || pyOp == "max") return pyOp.str() + "(" + a + ", " + b + ")";
  return "(" + a + " " + pyOp.str() + " " + b + ")";
}

/// ``expr`` shifted by the constant ``offset``.
inline std::string offsetExpr(const std::string& expr, int64_t offset) {
  if (offset > 0) return "(" + expr + " + " + std::to_string(offset) + ")";
  if (offset < 0) return "(" + expr + " - " + std::to_string(-offset) + ")";
  return expr;
}

ASTNode declareTransient(const std::string& name, std::string dtype, std::vector<std::string> shape,
                         bool isArray = false);
/// ``array[iters] = <expr>`` with the write access filled in; the caller sets ``expr``.
ASTNode elementAssign(const std::string& array, const std::vector<std::string>& iters);
/// ``inner`` wrapped in one ``do iter = 1, bound`` loop per bound, the first outermost.
ASTNode wrapInUnitLoops(ASTNode inner, const std::vector<std::string>& iters, const std::vector<std::string>& bounds);
/// resolveExtent of every dim of an elemental's shape.
std::vector<std::string> elementalExtents(mlir::Value shape, unsigned rank);

/// The array an assignment to ``dest`` writes, following the current allocation alias of a declare.
std::string targetName(mlir::Value dest);

/// The array a ``fir.box_dims`` operand describes: the value under its converts and loads, and its Fortran name.
std::pair<mlir::Value, std::string> boxDimsArray(mlir::Value box);

std::string scfSynthName(mlir::Value v);

// Renders an scf.index_switch selector value to its DaCe expression (while-carried synth, or the real host expression).
std::string scfSwitchValueName(mlir::Value v);

/// (result, yielded value) pairs of an enclosing scf.if to assign just before the keyed op of the walked arm.
using YieldSnapshots = std::map<mlir::Operation*, std::vector<std::pair<mlir::Value, mlir::Value>>>;
std::vector<ASTNode> walkSCFBeforeRegion(mlir::Block& block, const YieldSnapshots& snapshots = {});

std::vector<ASTNode> buildMergeLibcall(hlfir::AssignOp assign, hlfir::ElementalOp elem);

std::vector<ASTNode> buildElementalAssign(hlfir::AssignOp assign, hlfir::ElementalOp elem);

std::vector<ASTNode> buildElementalCountLibcall(hlfir::AssignOp assign, hlfir::ElementalOp elem, mlir::Value dim);

std::vector<ASTNode> buildElementalAnyAllReduce(hlfir::AssignOp assign, hlfir::ElementalOp elem, std::string_view wcr,
                                                std::string_view identity, std::string_view pyOp);

/// Materialises hlfir.elemental into a synthetic transient of the elemental's dtype (libcall-over-elemental path);
/// returns {transient_name, AST_nodes}, empty on failure.
std::pair<std::string, std::vector<ASTNode>> materialiseElementalForLibcall(hlfir::ElementalOp elem);

}  // namespace hlfir_bridge
