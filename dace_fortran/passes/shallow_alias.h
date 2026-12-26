// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// Whole-module report of the shallow-alias analysis of ``hlfir-flatten-structs``: whether a derived type is one
// contiguous run of a single scalar type, so that an array-of-structs pointer can alias it without a deep copy.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "mlir/IR/BuiltinOps.h"

namespace hlfir_bridge {

/// One record type's shallow-alias verdict.
struct ShallowAliasInfo {
  std::string name;        ///< the derived type's record name
  bool shallow_aliasable;  ///< true iff it can be pointer-aliased to AoS
  int64_t count;           ///< contiguous element count when aliasable, else 0
  std::string elem_dtype;  ///< uniform element dtype when aliasable, else ""
};

/// Run the shallow-alias analysis over every derived type the module declares
/// (deduplicated by record name) and return one verdict each.  Pure read-only
/// diagnostic; mutates nothing.
std::vector<ShallowAliasInfo> computeShallowAliasReport(mlir::ModuleOp module);

}  // namespace hlfir_bridge
