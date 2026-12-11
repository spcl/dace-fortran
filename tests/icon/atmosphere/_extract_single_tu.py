# Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Extract one ICON atmosphere kernel into a single, self-contained, COMPILING .f90 -- the input->single-TU stage for the dynamical core.  Mirrors :mod:`icon.ocean._extract_single_tu` but inlines the halo exchange (sync_patch_array/exchange_data) instead of externalising it; the inliner's monomorphisation pass devirtualises the t_comm_pattern dispatch.

Pipeline: merge_used_modules -> inline_to_single_tu(expand_cpp, tolerate_external_uses, monomorphize) -> gfortran -fsyntax-only.
Runs as a memory-capped subprocess (fparser on the ~140k-line merged closure can OOM the host).  Prints RESULT/TU_PATH/TU_LINES on success.

Usage: _extract_single_tu.py <source_relpath> <module::entry> <out_dir> [mem_gb] [halo_mode] [loop_exchange] [keep_acc] [openacc]
"""

import os
import re
import resource
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path


def main(argv):
    source_relpath, entry, out_dir = argv[1], argv[2], Path(argv[3])
    mem_gb = float(argv[4]) if len(argv) > 4 else 12.0
    halo_mode = argv[5] if len(argv) > 5 else "inlined"
    # "0" drops __LOOP_EXCHANGE -- a DIFFERENT kernel, not a reordering: it swaps the automatic
    # transients between (nlev, nproma, nblks) and (nproma, nlev, nblks).
    loop_exchange = argv[6] != "0" if len(argv) > 6 else True
    keep_acc = argv[7] != "0" if len(argv) > 7 else False
    # "1" defines _OPENACC: ICON's GPU algorithm (atmo_config).
    openacc = argv[8] != "0" if len(argv) > 8 else False
    hard = resource.getrlimit(resource.RLIMIT_AS)[1]
    cap = int(mem_gb * 1024**3)
    if hard != resource.RLIM_INFINITY:
        cap = min(cap, hard)
    resource.setrlimit(resource.RLIMIT_AS, (cap, hard))
    os.environ.setdefault("UCX_VFS_ENABLE", "n")
    out_dir.mkdir(parents=True, exist_ok=True)

    from dace_fortran import inline_to_single_tu
    from dace_fortran.preprocess import merge_used_modules
    from tests.icon.atmosphere._atmo_harness import SRC, atmo_config, atmo_search_dirs

    cfg = atmo_config(halo_mode, entry, loop_exchange=loop_exchange, openacc=openacc)

    def log(m):
        print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

    t0 = time.time()
    try:
        log(f"merge_used_modules ({source_relpath}) [halo={halo_mode}]")
        merged = merge_used_modules((SRC / source_relpath).read_text(), search_dirs=atmo_search_dirs())
        mp = out_dir / "merged.F90"
        mp.write_text(merged)
        log(f"  {len(merged.splitlines())} lines merged")

        # force-include comm-pattern arm module(s): USE-graph merge never reaches them (only via the externalised factory), and the inliner prunes non-USE-reachable modules before monomorphisation can retype to the arm -- so also inject `USE <arm-module>` into the entry module to keep it alive until the retype makes it reachable.
        sources = {str(mp): merged}
        for name, content in cfg["extra_sources"].items():
            sources[str(out_dir / name)] = content
            log(f"  spliced extra source {name} ({len(content.splitlines())} lines)")
        entry_mod = entry.split("::")[0]
        use_lines = []
        for rel in cfg["force_include"]:
            content = (SRC / rel).read_text()
            sources[str(SRC / rel)] = content
            m = re.search(r"(?im)^\s*MODULE\s+(\w+)\s*$", content)
            if m:
                use_lines.append(f"  USE {m.group(1)}")
            log(f"  force-included {rel} (module {m.group(1) if m else '?'}, {len(content.splitlines())} lines)")
        if use_lines:
            merged, nsub = re.subn(
                rf"(?im)^(\s*MODULE\s+{re.escape(entry_mod)}\s*$)",
                lambda mm: mm.group(1) + "\n" + "\n".join(use_lines),
                merged,
                count=1,
            )
            sources[str(mp)] = merged
            log(f"  injected {len(use_lines)} force-include USE(s) into module {entry_mod} (matched {nsub})")

        log("inline_to_single_tu(expand_cpp, tolerate_external_uses, monomorphize)")
        tu = inline_to_single_tu(
            sources,
            entry=entry,
            out_dir=out_dir,
            name="kernel_tu",
            expand_cpp=True,
            defines=cfg["defines"],
            include_dirs=[SRC / "include"],
            external_functions=cfg["external_functions"],
            do_not_emit=cfg["do_not_emit"],
            make_return_false=cfg["make_return_false"],
            rename_specifics=cfg["rename_specifics"],
            specialize_at_source=cfg["specialize_at_source"],
            keep_type_components=cfg.get("keep_type_components"),
            checkpoint_dir=(os.environ.get("ATMO_CHECKPOINT_DIR") or None),
            tolerate_external_uses=True,
            keep_acc_directives=keep_acc,
        )
        if openacc:
            tu_path = Path(tu)
            tu_path.write_text(
                "! Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.\n"
                "! SPDX-License-Identifier: GPL-3.0-or-later\n" + tu_path.read_text()
            )
        if openacc:
            header = "! Copyright 2026 ETH Zurich and the dace-fortran authors. All rights reserved.\n"
            header += "! SPDX-License-Identifier: GPL-3.0-or-later\n"
            Path(tu).write_text(header + Path(tu).read_text())
        n = len(Path(tu).read_text().splitlines())
        log(f"  single TU: {n} lines in {time.time() - t0:.0f}s")
        print(f"TU_PATH: {tu}", flush=True)
        print(f"TU_LINES: {n}", flush=True)

        log("gfortran -fsyntax-only")
        cdir = out_dir / "cc"
        cdir.mkdir(exist_ok=True)
        cf = cdir / Path(tu).name
        shutil.copy(tu, cf)
        # -fallow-argument-mismatch: inlined halo leaves raw, interface-less mpi_* calls with varying buffer types across wrappers -- same as any real MPI build needs.
        r = subprocess.run(
            ["gfortran", "-fsyntax-only", "-ffree-line-length-none", "-fallow-argument-mismatch", cf.name],
            check=False,
            cwd=str(cdir),
            capture_output=True,
            text=True,
        )
        if r.returncode != 0:
            print(r.stderr[-6000:], flush=True)
            print(f"RESULT: FAIL compile after {time.time() - t0:.0f}s", flush=True)
            return 1
        log(f"  COMPILES in {time.time() - t0:.0f}s total")
        print("RESULT: PASS", flush=True)
        return 0
    except MemoryError:
        print(f"RESULT: FAIL MemoryError (hit {mem_gb}GB cap) after {time.time() - t0:.0f}s", flush=True)
        return 2
    except Exception:
        traceback.print_exc()
        print(f"RESULT: FAIL after {time.time() - t0:.0f}s", flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
