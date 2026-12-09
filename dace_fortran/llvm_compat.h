// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// ============================================================================
// llvm_compat.h  --  LLVM-major-version shims for the bridge (LLVM 22 and 23).
// ============================================================================
// Every construct whose spelling differs between the supported majors lives
// here behind LLVM_VERSION_MAJOR, so the passes stay version-agnostic and
// adding a major is a one-file edit.  Keep in sync with CMakeLists.txt's
// LLVM_SUPPORTED_VERSIONS and llvm_toolchain.py's SUPPORTED_LLVM_VERSIONS.
// ============================================================================
#pragma once

#include <cstdint>

#include "flang/Optimizer/Dialect/CUF/Attributes/CUFAttr.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "llvm/Config/llvm-config.h"
#include "mlir/IR/Builders.h"

namespace hlfir_bridge {

/// ``hlfir.declare`` through the explicit-result-types builder, which pins both
/// result types instead of letting the short builder infer them.
///
/// The ``storage`` / ``storage_offset`` operands (FortranVariableStorageOpInterface)
/// and ``skip_rebox`` / ``dummy_arg_no`` are absent/default here: these declares
/// describe freshly allocated local temps.
/// ``fortranAttrs`` marks such a temp (e.g. ``allocatable`` for a heap box slot).
inline hlfir::DeclareOp createDeclare(mlir::OpBuilder& b, mlir::Location loc, mlir::Type resultType0,
                                      mlir::Type resultType1, mlir::Value memref, mlir::Value shape,
                                      mlir::ValueRange typeparams, mlir::StringAttr uniqName,
                                      fir::FortranVariableFlagsAttr fortranAttrs = {}) {
  return b.create<hlfir::DeclareOp>(loc, resultType0, resultType1, memref, shape, typeparams,
                                    /*dummy_scope=*/mlir::Value{},
                                    /*storage=*/mlir::Value{},
                                    /*storage_offset=*/static_cast<std::uint64_t>(0), uniqName, fortranAttrs,
                                    /*data_attr=*/cuf::DataAttributeAttr{},
                                    /*skip_rebox=*/mlir::UnitAttr{},
                                    /*dummy_arg_no=*/mlir::IntegerAttr{});
}

/// One entry per ``hlfir.declare`` operand segment; a short array silently reads past its end.
inline mlir::NamedAttribute declareSegments(mlir::OpBuilder& b, bool hasShape) {
  llvm::SmallVector<std::int32_t, 5> sizes{1, hasShape ? 1 : 0, 0, 0, 0};
  return b.getNamedAttr("operandSegmentSizes", b.getDenseI32ArrayAttr(sizes));
}

}  // namespace hlfir_bridge
