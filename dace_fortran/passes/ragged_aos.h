// Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
// SPDX-License-Identifier: GPL-3.0-or-later
// ``type(t) :: a(N)`` with ``real, allocatable :: w(:, ...)`` members allocated with RUNTIME extents is flattened
// ELLPACK-style into ``<a>_<w>(outer..., cap_1, ..., cap_r)``, padded to the maxima over all ALLOCATE sites, plus
// ``<a>_<w>_len(outer..., r)``: each element's live extents (extent + 1, 0 while unallocated), which whole-member
// reads, ``SIZE`` and ``ALLOCATED`` use.  A lower bound other than 1 must be the same constant at every ALLOCATE.
// Boundable extents are side-effect-free arithmetic over values available before the loops, or the counter of ``x = 0;
// DO i = lo, hi; [IF (c)] x = x + 1; END DO`` right before the ALLOCATE (bounded by the trip count).  Anything else is
// left alone and the bridge rejects the ALLOCATE.

#pragma once

#include <string>

#include "flang/Optimizer/HLFIR/HLFIROps.h"
#include "llvm/ADT/StringRef.h"

namespace hlfir_bridge {

/// Whether every ``ALLOCATE(decl(i...) % memName(...))`` site can be flattened by
/// :func:`flattenRaggedAosMember`.
bool raggedAosMemberFlattenable(hlfir::DeclareOp decl, llvm::StringRef memName);

/// Flattens ``decl``'s allocatable member ``memName`` into the padded companion
/// ``flatName`` and the extent table ``flatName + "_len"``; rewrites every access.
/// A module array the kernel does not ALLOCATE (the host did) reads its outer extents
/// from its descriptor, and its companions are named in the kernel's scope instead:
/// kernel transients, since nothing carries them across calls.  Unless the kernel is shown to release every such
/// member before it returns, the companion carries ``kUnbindableAttr`` and bindings are
/// refused. Requires :func:`raggedAosMemberFlattenable`.
void flattenRaggedAosMember(hlfir::DeclareOp decl, llvm::StringRef memName, const std::string& flatName);

/// Once every member of the array of records ``decl`` is flattened, drops its allocation runtime calls and the
/// ``ALLOCATED`` guards around them; does nothing while any element is still accessed.
void dropUnusedRecordArray(hlfir::DeclareOp decl);

}  // namespace hlfir_bridge
