#!/bin/bash
# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# Shared icon.mk link-line patching skeleton for the ICON DaCe configure scripts.
#
# Sourced by scripts/configure_icon_dace_cpu.sh,
# scripts/configure_icon_solve_nh_cpu.sh and scripts/icon_daint_common.sh.
# The FINAL ICON link rule in icon.mk must carry the DaCe library AFTER
# $(link_files) (which provides the ICON module symbols the .so shim
# forwards reference); --no-as-needed keeps it live under Ubuntu's
# default --as-needed.  The anchor below is byte-identical to the link
# rule ICON generates -- do NOT reformat it.  Each caller passes its own
# link suffix because the three are intentionally different:
#   * configure_icon_dace_cpu.sh .... -l:libvelocity_inner_wrap.so
#   * icon_daint_common.sh ........... -lvelocity_inner_wrap (plain -l:
#     nvfortran does not recognise the colon form, job 4479047)
#   * configure_icon_solve_nh_cpu.sh . the dual-rpath solve_nh pair
#     (Fortran wrapper .so plus _sdfg_build/dacecache/build/libsolve_nh.so)
#
# The anchor-missing WARNING stays in the caller (each message names its
# own library); this helper only reports patched / already-patched and
# returns 1 when the anchor is absent.

# Patch the FINAL ICON link rule in icon.mk in the current directory.
#   $1 = link suffix appended after the anchor (including leading space)
#   $2 = log tag printed in the [...] prefix (e.g. configure_icon_dace_cpu)
#   $3 = noun for the success message (e.g. libvelocity_inner_wrap.so)
# Returns 0 when patched or already patched, 1 when the anchor is absent.
icon_patch_link_line() {
  local link_suffix=$1 log_tag=$2 patched_detail=$3
  local link_old link_new
  link_old='$(silent_FCLD)$(FC) -o $@ $(make_FCFLAGS) $(FCFLAGS) $(ICON_FCFLAGS) $(LDFLAGS) $(link_files) $(shell . ./collect.extra-libs) $(LIBS)'
  link_new="${link_old}${link_suffix}"
  if grep -qF -- "${link_old}" icon.mk; then
    if grep -qF -- "${link_new}" icon.mk; then
      echo "[${log_tag}] icon.mk link rule already DaCe-patched"
    else
      # Use python (always present per ICON's bundled-mtime requirement)
      # rather than sed -- the link line has ``$(...)`` and shell special
      # chars that would need awkward escaping.
      python3 - "${link_old}" "${link_new}" <<'PYEOF'
import pathlib, sys
p = pathlib.Path("icon.mk")
src = p.read_text()
old, new = sys.argv[1], sys.argv[2]
assert old in src
p.write_text(src.replace(old, new))
PYEOF
      echo "[${log_tag}] icon.mk link rule patched to append ${patched_detail}"
    fi
    return 0
  fi
  return 1
}
