# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later

# Changelog

All notable changes to dace-fortran. `helpers/release_patch.sh` adds a section per release
(unreleased work accumulates under `## Unreleased` below; releases are cut from a clean main
whose CI is green).

## 2.0.0a9 (2026-12-27)

- Relative `out_dir`, output, source and include paths work in the three flang drivers, and relative
  `compile_commands.json` entries are no longer skipped.
- `preprocess_cli --inplace` keeps the file mode.
- `#if` expressions with `!=` select the right arm in the OpenACC residency scan.
- `build_sdfg_from_files` refuses inputs that share a base name instead of overwriting one.

Wrong results without an error, now fixed:

- An array member or section passed to a dummy with another lower bound (`v(0:n)` to `a(n+1)`) keeps its elements.
- A module variable keeps its initial value when a file that uses it is parsed before its module.
- A pointer read between two rebinds, or rebound in a branch, is refused instead of read through the later target.
- A copy keeps the value it read when a library call or reduction right after it writes the same array
  (`y = w` then `w = transpose(a)`).
- `ddot` and `sdot` read `n` elements from where each operand starts, with the increments of the call.
- `norm2`, `merge`, `spread` and `cshift` of an array section read the section, and sections of an array with another
  lower bound than 1 are not shifted in `dot_product`, `matmul`, `transpose`, `count`, `minloc`, `maxloc` and `cshift`.
- An array element used as an index is read again after a called procedure changed it.
- An actual whose constant shape differs from the dummy's in more than the last dimension is refused. Shapes known only
  at run time are not compared.

Now supported, refused or failed before:

- BLAS and LAPACK operands that start at an element or a section, partial windows and increments.
- `SUM`, `PRODUCT`, `MINVAL` and `MAXVAL` with `DIM=` of an array section or into one, array constructors of array elements, `%re` and
  `%im` through a copied dummy, and assignments after a second `ALLOCATE`.
- Entry names longer than about 50 characters, records nested in the C shim, and `bind(c)` in the output of the inliner.
- `use, non_intrinsic ::`, `module x ! comment`, declarations after `#ifdef` in a stubbed procedure, and `IF (i)` resolved
  per scope.

Changed interface:

- A caller of the SDFG passes the lower bounds of a POINTER or ALLOCATABLE member that holds records
  (`offset_<name>_d<i>`), as for members of intrinsic type. The generated bindings do it.

Now a clear error:

- BLAS functions without a lowering (`dnrm2`, `dasum`, `idamax`), allocatable or pointer members below an array of derived
  type, rank-2 allocatable members of a struct array, and sources with the same stem in `emit_hlfir`.
- At run time: a module record's member that the kernel allocates and the caller left unallocated, and an array of
  records with another lower bound than 1 that goes through the generated bindings.
- `ddot` and `sdot` with an increment that is not a positive literal.

Known limits:

- A `DIM=` reduction of an expression, and a reduction or `COUNT` into a section of a struct member, can be refused with
  an error about unresolved symbols.
- Shapes of actual and dummy that are known only at run time are not compared.
- A pointer member that holds records which cannot be split into arrays is read with the lower bounds of the dummy.
- A module record's member that only an assignment allocates (`g%k = expr`) has to be allocated by the caller.

## 2.0.0a8 (2026-12-26)

### Character flags
- **Wrong results:** a character flag passed as a literal (`call addusxx_g(..., 'r', ...)`) now selects the arm Fortran
  selects. Before, every call silently computed the first arm the callee tests (`'c'`). QE `h_psi` on the gamma-only
  exact-exchange path passes such flags.
- **Breaking:** an entry that tests one of its own `CHARACTER` dummies needs the value when the SDFG is built, e.g.
  `build_sdfg(..., character_values={"flag": "c"})`. Before, the build silently took the first arm.

### Fortran lowering and builder
- Kill reaching allocation sites on bare and guarded `DEALLOCATE` (`fir.freemem`) and scope `kAllocAlias` across
  conditional arms so independent allocatable lifetimes split into distinct SDFG transients.
- Hoist branch-computed transient extent sizing ahead of dominating conditionals in a linear-time builder pass
  (`hoist_conditional_sizing`), running before entry symbol initialization and signature freeze while guarding against
  non-size symbol leaks.
- Reset `indexStack()` and `kForceSubscripts` at `extractAST` entry so aborted walks cannot leak thread-local state.
- Wire `inline_external` arguments in call order instead of name order.
- Fixes for ICON tracer advection, by Faveo Hörold (#38, #45): whole-array and rank-reducing section actuals, `STAT=`
  results in conditions, runtime-sized nested record locals, module record component aliases, mixed-kind `DOT_PRODUCT`,
  rebindable pointers to record arrays, and a double free of LLVM globals at interpreter exit.

### Explicit errors
- **No made-up binding values:** a free symbol the generated binding cannot source is an error when the binding is
  built. Before, one that sizes no array was silently set to 0, also when a loop bound or a subset read it.
- A module array allocated and freed under different conditions stays an argument. Before, it became scratch storage of
  the kernel and the host lost its values.
- An integer division assigned to a symbol truncates for array elements too (`nb = (nh(1) + 3) / 4`), and one that is
  neither provably integer nor provably real is an error.
- A runtime call without a lowering is an error that names it. Before, it was dropped.
- An FFT on a section of a remapped pointer builds.
- **Wrong results:** a pointer remap that keeps the rank (`p(1:n*m, 1:1) => a(n, m)`) uses the pointer's shape. Before, it
  was read in the target's shape.
- An unknown dtype in the C shim and a flang without its intrinsic modules are errors that name the cause.
- Remove the environment variable `HLFIR_ERROR_HELPERS`. Use `apply_external_functions(do_not_emit=[...])`.

### Packaging and cleanup
- Requires dace-extended 1.2.0, which 2.0.0a7 cannot import.
- Follow the new default allocation lifetime of dace-extended 1.2.0, so that arrays sized inside an `IF` still get their size
  before they are allocated and arrays private to a loop still go on the stack.
- `optimize` reads integer `PARAMETER` tables as their values, so a loop over a local array indexed through one
  (`iqx = qx_ind(ix)`) becomes a map. With dace-extended 1.2.0, ICON's graupel otherwise ran past 15 minutes in `optimize`.
- `optimize` asks each loop once per round whether it can become a map. Asking a refused loop again after every lifted one
  made CloudSC run for hours with dace-extended 1.2.0.
- **Breaking:** the extra is named `dace-fortran[dace-extended]`, after the package it installs. `[extended]` is gone.
- `optimize` uses `VersionUnderConstraintPremises`, the name dace-extended 1.2.0 keeps for `ParallelizeUnderConstraint`.
- Require Python `>=3.12`, add `sympy` to the `testing` dependency group, declare the `ordered-set` dependency,
  and update typing to Python 3.12 PEP 695 style.
- Remove the duplicate compile-line matcher and unused `loop_lower` symbol mirror.
- Remove the debug switches `DACE_HLFIR_DEBUG_FLATTEN`, `DACE_FLATTEN_DEBUG_DESIGNATE`, `HLFIR_INLINE_TRACE` and
  `HLFIR_BOUNDS_REMAP_TRACE`. `DACE_HLFIR_TRACE_PASSES` still prints each pass as it runs.
- Remove unused bridge functions and other dead code, 77 vendored CloudSC files that no test reads, and references to
  documents that do not exist.
- Drop the wording and notes about LLVM 21 and the FaCe branch, which are no longer supported or needed.

## 2.0.0a7 (2026-12-13)

### Dependencies and tests
- Require `dace-extended>=1.1.2` (fixes the CloudSC crash `'BooleanTrue' object has no attribute 'args_cnc'`).
- Clean up MPI halo tests: remove the strict xfail on `test_empty_slab_needs_no_derived_datatype` (passes on
  `dace-extended>=1.1.1`) and drop the obsolete derived-receive lifecycle test (strided receives are packed since
  `dd9f303e`).

## 2.0.0a6 (2026-12-13)

### Fortran lowering and bindings
- Preserve caller/allocation lower bounds for deferred-shape and array-of-record arguments, including array member
  queries.
- Restore guarded AoS lift and common-domain copy-outs. Support both fir.shape and fir.shape_shift extent sources
  without null dereferences.
- Copy pointer-record members through generated bindings and keep the Fortran runtime library off the SDFG
  shared-library SONAME.
- Keep refreeze/drift handling compatible with DaCe-reserved symbols, and derive member lower bounds from binding plan
  member paths.
- Inline ICON velocity_tendencies into solve_nh and generate the solve_nh binding from ICON's own polymorphic state and
  default flags.

### MPI and distributed execution
- Preserve explicit MPI buffer/count semantics, computed counts, request/status behavior, and section views. Reject
  unsupported strided operations explicitly.
- Permit counted prefixes and zero counts within packed buffer extents, retain overrun checks, preserve unreceived
  elements and status on failed/truncated receives, and let negative scalar counts reach MPI as MPI_ERR_COUNT.
- Run MPI tests at their required two- or four-rank sizes and use a broadcast scratch path for root-built artifacts.
- Exercise real ICON halo exchanges, user communicators, one-sided windows, and distributed numerical comparisons.

### Correctness fixes
- Construct complex BLAS scale literals with their actual scalar type and emit valid complex component method calls in
  tests.
- Preserve original inputs on conditional paths when length-one output arrays are staged as scalars.
- Keep value-record callback companions extent-only, matching caller marshal and callee bind(c) shim slots exactly.

### Maintenance
- Deduplicate builder/binding helpers, pass utilities, tests, and release tooling. Tighten nested dtype/rank checks and
  generated argument ordering.

## 2.0.0a5 (2026-12-03)

### Fixes
- An in-place FFT on an array section (QE vexx's `invfft` on one wave column) reads and writes one View, so the
  transform stays in place on that section instead of writing a second container.

## 2.0.0a4 (2026-12-03)

The tag `v2.0.0a4` points at `122e4b6`, one commit before the version bump, so its source still reports 2.0.0a3.
The PyPI and GitHub release files were built from the bumped tree and report 2.0.0a4. Both carry the same code.

### Fixes
- A Fortran integer division assigned to a symbol truncates (QE newdxx's `numblock = (ngms + 255) / 256` reached the interstate edge as true division).

## 2.0.0a3 (2026-12-01)

### Fixes
- Generated interfaces no longer inherit scoped-name collisions from a previously built kernel.

## 2.0.0a2

Requires `dace-extended>=1.0.5`.

- optimize: a loop is versioned at run time only where LoopToMap refused it for a loop-invariant branch
  (ParallelizeUnderConstraint after LoopToMap).
- Parallelization gate: a loop versioned at run time counts as parallelized.
- Tests: four exact duplicates dropped; three structure-and-value pairs folded into one test each; the QE h_psi
  numerical check is skipped on this line.
- Toolchain: LLVM 22 is the core version and runs every CI lane; LLVM 23 is supported and its fast lane gates CI.
  LLVM 21 is no longer supported.
- Bridge: copies of one inlined OPTIONAL dummy bound through a present test stay separate variables (ICON solve_nh:
  `z_dwdz_dd`'s memset wrote `exner`).
- Bridge: an automatic array's bound read from an array element is a value symbol seeded at entry.
- Builder: a local no statement assigns is defined as 0 at entry; a presence flag the bridge adds (`x_allocated`,
  `x_present`) is not such a local.
- `ALLOCATE(x, SOURCE=y)`: a scalar copy is lowered, the source's literal lower bounds are kept (QE h_psi), and a form
  the pass cannot model stays a runtime call the bridge refuses where the kernel makes it.
- Bindings: a free symbol with no source is refused only if it sizes an array, and a record member pointing back to its
  container is walked once (ICON ocean `solve_free_sfc` recursed without end).

## 2.0.0a1

The 2.x line targets DaCe extended: install `dace-fortran[extended]` (needs `dace-extended>=1.0.2`, Python >= 3.12).
Upstream DaCe lacks the extended-only APIs the frontend uses, such as `specialize_symbols`, so the `[dace]` extra is
removed from 2.x. Users of upstream DaCe pin `dace-fortran<2`, the 1.x line.
