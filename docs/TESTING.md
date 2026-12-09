# Testing dace-fortran: e2e lanes, flags, environment

Lane commands live in the README's [Testing section](../README.md#testing) (copied from
`.github/workflows/fortran-ci.yml`); this page covers how to run the e2e lanes locally.

## Running the e2e lanes locally

- **Sequential, one build at a time.** `tests/e2e/conftest.py` pins `DACE_compiler_build_jobs=1`: each kernel is a single very large TU (CloudSC ~25k lines) whose `-O3` compile peaks in the multi-GB range, and concurrent compiles OOM the box. Never run the e2e lane under xdist.
- **Compile flags.** The lanes build with `BITEXACT_CPU_ARGS` (`tests/_util.py`): `-O3 -march=native -fno-fast-math -ffp-contract=off -fno-math-errno -fno-trapping-math` (no reassociation, no FMA contraction — that's what makes bit-exactness achievable), plus a memory budget of roughly 6–9 GB built from four params. `--param ggc-min-expand=100 --param ggc-min-heapsize=6291456` sets the GC budget: gcc collects once the heap passes `max(heapsize, live * (1 + expand/100))`, so every kernel but CloudSC (live set well under a GB) never collects at all, while CloudSC stays bounded instead of reaching ~12 GB. `--param max-inline-recursive-depth=4 --param max-inline-recursive-depth-auto=4` (gcc default 8) halves recursive inlining, the main driver of function-size blowup on a 25k-line TU, and `--param max-gcse-memory=524288` (KB, so 512 MB; default 128 MB) is a hard budget past which global CSE bails instead of growing without bound. The ggc pair does not affect codegen at all; the inline and gcse caps do, but neither licenses FP reassociation, so both numerical bars still hold. ⛔ Don't drive `ggc-min-expand` toward 0 to "save memory" — measured, `expand=0` left vexx peaking at 871 MB against a 9 GB cap (it bought nothing, only CloudSC is near the limit) while one `cc1plus` burned 41 min of CPU on a single TU without finishing.
- **Environment.** Set `PYTHONHASHSEED=0` (deterministic SDFG hashing) and, if anything in the run imports mpi4py, the anti-hang vars `HWLOC_COMPONENTS=-gl UCX_VFS_ENABLE=n OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,vader,tcp PMIX_MCA_gds=hash MPI4PY_RC_INITIALIZE=0`.
- **Memory-tight boxes.** Wrap the run in a cgroup so a runaway peak can't take the session down, e.g. `systemd-run --user --service-type=oneshot --wait -p MemoryMax=10G --working-directory=$PWD -- python3 -m pytest -m e2e ...`. Note: with `--wait`, pytest's stdout goes to the journal (`journalctl --user -u <unit>`), not to a shell redirect.

## Test layout convention

Top-level `tests/*_test.py` are single-file portable tests; subdirectories (`tests/blas/`,
`tests/qe/`, `tests/icon/`, `tests/bindings/`, ...) are feature areas holding probes, ports
and fixtures for one component. CI lane membership is by path (`--ignore=` lists), so do not
move a test file without updating `.github/workflows/fortran-ci.yml` in the same diff.

## Validated corpora

Construct-level suite (types, control flow, allocatable/pointer, slicing/intrinsics, reductions,
BLAS/LAPACK, derived types, MPI send/recv); ICON ocean + atmosphere dycore/graupel/velocity-advection
+ full ICON-from-source integration (`tests/icon/`); Quantum ESPRESSO `exx` (`tests/qe/`);
CLOUDSC (`tests/cloudsc/`); NPB LU (`tests/npb/`); FV3; LULESH; build-system integration
(`tests/buildsys_integration/`); binding-specific tests (`tests/bindings/`).
