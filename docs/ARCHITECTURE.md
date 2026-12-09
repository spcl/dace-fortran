# Architecture: where code lives and who owns what

Three stages, three owners:

1. **Source text → HLFIR** (`dace_fortran/preprocess.py`, `dace_fortran/fparser_inliner.py`,
   `dace_fortran/flang_codebase.py`). Text rewrites, single-TU inlining, per-TU flang
   invocation. New source-level handling goes in `preprocess.py` (regex/text) or the
   vendored `dace_fortran/inliner/ast_desugaring/` (fparser AST).
2. **HLFIR → SDFG** (`dace_fortran/builder/`: `SDFGBuilder` + `emit_*` modules, passes
   in `dace_fortran/passes/`, the C++/MLIR bridge in `dace_fortran/bridge/`). New
   Fortran-construct lowering goes in the matching `builder/emit_*.py`; a new DaCe-side
   optimization is a pass in `passes/` wired through `dace_fortran/pipelines.py`.
   Whole-SDFG recipes live in `pipelines.py` (`optimize` is the e2e pipeline).
3. **SDFG → Fortran-callable `.so`** (`dace_fortran/bindings/`: `emit_bindings`,
   `block_builders`, `flatten_plan`, `frozen_signature`, `bind_c_shim`,
   `build_fortran_library`, `acc_transfers`, `loop_copy`; templates in
   `bindings/templates/`). New wrapper-side handling goes in `block_builders.py`;
   a new intrinsic lowering spec goes in `dace_fortran/intrinsics/`.

Supporting pieces: `dace_fortran/libraries/` (DaCe library nodes + shipped Fortran
runtime; each library self-registers in its own `__init__`), `dace_fortran/data/`
(distributed data), `dace_fortran/external*.py` (calls left un-inlined),
`dace_fortran/omp_threads.py` / `persistent_transients.py` / `loop_unroll.py` /
`demote_symbols.py` / `integer_power_exponents.py` (single-pass DaCe wrappers used
by the pipeline), `dace_fortran/emit_hlfir.py` + `llvm_toolchain.py` (tier-3
translation-unit driving).

Tests mirror the stages: unit tests per module under `tests/`, production-kernel
differentials under `tests/e2e/` (see [TESTING.md](TESTING.md)), build-system
integration under `tests/buildsys_integration/`.
