# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later

# Changelog

All notable changes to dace-fortran 1.x, the line following upstream DaCe `main`.

## 1.7.1 (2026-12-27)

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
- `dcopy` from an array section copies `n` elements from where the section starts. Before, it copied the whole array.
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

## 1.7.0 (2026-12-26)

### Breaking
- DaCe is no longer a direct dependency: install `pip install "dace-fortran[dace]<2"`. Without DaCe, importing
  `dace_fortran` is an error that names the extra.
- The extra allows DaCe 2.0.0b4 only. A later DaCe with the symbol registry needs dace-fortran 2.x.

### Fixes
- **Wrong results:** a pointer to a whole object (`p_pat => p_patch % comm_pat_e`) reads its array members with the
  target's lower bounds. Before, the generated binding passed 0 and every read was one element off (ICON's halo exchange).
- **Wrong results:** an OPTIONAL dummy of a procedure inlined several times no longer takes the name of another call's
  array. In ICON's `solve_nh`, writes to `z_dwdz_dd` went to `exner`.
- A local array whose bound is an array element (`z_dwdz_dd(nproma, kstart_dd3d(p_patch % id) : nlev, nblks)`) takes that
  element's value at entry.
- A Fortran local that no statement assigns is set to 0 at entry and is no longer an argument (ICON ocean's `n_it_sp`).
- **No made-up binding values:** a free symbol the generated binding cannot source is an error when the binding is
  built. Before, one that sizes no array was silently set to 0, also when a loop bound or a subset read it.
- A module array allocated and freed under different conditions stays an argument. Before, it became scratch storage of
  the kernel and the host lost its values.
- An integer division assigned to a symbol truncates for array elements too (`nb = (nh(1) + 3) / 4`), and one that is
  neither provably integer nor provably real is an error.
- A runtime call without a lowering is an error that names it. Before, it was dropped, `ALLOCATE(p, SOURCE=y)` of a
  pointer included.
- An FFT on a section of a remapped pointer builds.
- **Wrong results:** a pointer remap that keeps the rank (`p(1:n*m, 1:1) => a(n, m)`) uses the pointer's shape. Before, it
  was read in the target's shape.
- An unknown dtype in the C shim and a flang without its intrinsic modules are errors that name the cause.
- Remove the environment variable `HLFIR_ERROR_HELPERS`. Use `apply_external_functions(do_not_emit=[...])`.
- `specialize_scalars` raises on a loop variable or a written scalar, also under `python -O`. `specialize_scalar` is
  gone, pass one entry to `specialize_scalars`.

### Cleanup
- Remove the debug switches `DACE_HLFIR_DEBUG_FLATTEN`, `DACE_FLATTEN_DEBUG_DESIGNATE`, `HLFIR_INLINE_TRACE` and
  `HLFIR_BOUNDS_REMAP_TRACE`. `DACE_HLFIR_TRACE_PASSES` still prints each pass as it runs.
- Remove unused bridge functions and other dead code, 77 vendored CloudSC files that no test reads, and references to
  documents that do not exist.
- Drop the wording and notes about LLVM 21 and the FaCe branch, which are no longer supported or needed.

## 1.6.1 (2026-12-25)

### Fixes
- **Wrong results:** a character flag passed as a literal (`call addusxx_g(..., 'r', ...)`) now selects the arm Fortran
  selects. Before, every call silently computed the first arm the callee tests (`'c'`). QE `h_psi` on the gamma-only
  exact-exchange path passes such flags.
- A flag whose value is not known when the SDFG is built, such as a `CHARACTER` dummy of the entry, still takes the
  first arm. The build now prints a warning that names the variable and the literal it assumes.
- A character argument that an inlined procedure only passes on no longer becomes a required argument of the SDFG.
- Fix a double free of LLVM globals at interpreter exit with a monolithic `libMLIR.so`, by Faveo Hörold (#38).

## 1.6.0 (2026-12-23)

Requires `dace>=2.0.0b4`, the first DaCe release on PyPI with FaCe merged.

### Changes
- Remove `dace_fortran.dace_setup` and the `dace-fortran-setup-dace` entry point now that the required DaCe changes live on DaCe `main`.
- Bridge: kill reaching allocation sites on `DEALLOCATE`, scope branch aliases cleanly, and reset `indexStack` between `extractAST` runs (`ef24fcc4`, `a912db0f`).
- Builder: hoist branch-computed transient sizing before allocating conditionals and guard against leaking non-size symbols (`c1b779b6`, `a912db0f`).
- Bridge: delinearise element-wise sequence association past the first dimension (`cc2092d1`).

## 1.5.0 (2026-12-13)

Pins DaCe FaCe 575ca204ec, as 1.4.3.

### Changes
- remove dead binding plumbing, orphan templates and duplicate helpers (7217562b)
- Review cleanup: headers on new helpers, no leading-underscore module name (ba57eae6)
- reuse: shared helpers in builder, inliner, fortran_io, passes and tests (80ee1f24)
- bindings, fortran_io: one dtype mapper, one home for c_string, absolute imports (3ccf84c4)
- Review cleanup: tests before __main__, typed provenance, no getattr (fa43677c)
- builder: drop the unused SDFGBuilder.DTYPE alias (dfb50616)
- tests: pin the column index of the section-actual MPI buffer (954025a1)
- MPI: refuse unspliced section-alias chains and indexed section buffers (046aa634)
- bindings: rank drift check, strict dtype mapping, intrinsic extent guard (4473e0c6)
- builder: move self-free helpers out of SDFGBuilder into leaf modules (c02a4027)
- MPI: a whole-buffer use of a section-alias dummy resolves to its source slab (d901821f)
- builder: hoist redundant inline imports in emit_cfg, emit_tasklet, descriptors (91dd9dfb)
- inliner, fortran_io: absolute imports instead of parent-relative `..` (71ad5f8b)
- builder: break the descriptors <-> emit_cfg and access -> builder cycles (9a02cb3b)
- Header sweep: copyright + SPDX on every core C++/header source (8a51c772)

## 1.4.3 (2026-12-03)

Pins DaCe FaCe 575ca204ec, as 1.4.2.

### Fixes
- An in-place FFT on an array section (QE vexx's `invfft` on one wave column) reads and writes one View, so the
  transform stays in place on that section instead of writing a second container.

## 1.4.2 (2026-12-03)

Pins DaCe FaCe 575ca204ec, as 1.4.1.

### Fixes
- A Fortran integer division assigned to a symbol truncates (QE newdxx's `numblock = (ngms + 255) / 256` reached the
  interstate edge as true division).

## 1.4.1 (2026-12-01)

Pins DaCe FaCe 575ca204ec.

### Fixes
- Plain DaCe can load and reserialize SDFGs with unused frozen-signature metadata; binding signatures are available
  when dace-fortran is imported.
- `EXPONENT` uses DaCe's `frexp` wrapper.
- Generated interfaces no longer inherit scoped-name collisions from a previously built kernel.

## 1.4.0

Pins DaCe FaCe d527e94f61. Replaces the planned 1.3.1.

### Toolchain
- LLVM 22 is the core version and runs every CI lane; LLVM 23 is supported and its fast lane gates CI. LLVM 21 is no
  longer supported.

### Moved from DaCe FaCe into dace-fortran
- `dace_fortran.specialize`: `specialize_scalars`, `specialize_symbols`, `bake_symbols`, `scope_iterators` and
  `nested_bindings`, which only the Fortran frontend uses. FaCe keeps main's single `specialize_scalar`.
- `dace_fortran.config_propagation`: `ConfigPropagation`, which bakes namelist configurations into external SDFG
  variants behind a dispatcher. Its unit tests and the ICON velocity e2e test come with it.

### Fixes
- `ALLOCATE(x, SOURCE=y)` lowers to an allocation plus an assignment and keeps the source's lower bounds; the bridge
  refuses the forms the pass leaves.
- A module global the kernel allocates and frees within one call becomes a kernel-owned transient; no symbol is read
  off it.
- An inlined optional array dummy named like an entry variable stays its own variable.
- A free symbol with no source is a build error; a sourceless symbol is refused only if it sizes an array.
- Bindings: a member record that points back to its container is walked once (was a RecursionError).
- QE FFT calls transform only the array section they name.
- flang's extent clamp is peeled when a remap view's extent is rendered.
- Builder: two FaCe API differences.

### DaCe FaCe fixes picked up through the pin
- An array that each arm of a conditional sizes is allocated in every arm, and a transient is allocated after the
  branch that sizes it; the late allocation's early exit returns a list (a codegen race fix).
- Complex parts follow DaCe's fft-stockham approach (`.real`/`.imag`).

### Tests
- `vexx_bp_k_gpu` is checked against gfortran on the real and USPP exchange paths.
