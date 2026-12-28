# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""FV3 GFDL ``warm_rain`` kernel end-to-end: same source runs through the bridge and
f2py on one deterministic column, compared array-by-array. Carved from fv3gfs-fortran's
gdfl_cloud_microphys.F90, self-contained (tuning constants inlined, no derived
types/host init). real(4) kernel widened by the bridge -> loose comparison. Module-scope
saturation tables + lazy-init flag are kernel-written globals surfaced as inout args,
filled by qsmith_init_w on first call.
"""

from pathlib import Path

import numpy as np

from tests._util import build_sdfg, f2py_compile

_HERE = Path(__file__).parent
_KM = 40
_ENTRY = "warm_rain_mod::warm_rain_driver"
# Length of the water-saturation lookup tables (tablew/desw); module parameter qs_length in the source.
_QS_LENGTH = 2621

# Arguments warm_rain mutates (intent inout/out), in signature order after the
# scalars -- these are what we compare between the two paths.
_INOUT = ("tz", "qv", "ql", "qr", "qi", "qs", "qg", "vtr", "m1_rain", "w1")
_IN = ("dp", "dz", "den", "denfac", "ccn", "c_praut")


def _column():
    """Deterministic, physically-plausible single-column inputs (real(4))."""
    k = np.arange(1, _KM + 1, dtype=np.float32)
    a = {
        "qv": 0.010 * (1.0 - 0.02 * k),
        "ql": 0.0010 * np.sin(0.1 * k) ** 2,
        "qr": 0.0010 * np.sin(0.1 * k) ** 2,
        "qi": np.zeros(_KM),
        "qs": np.zeros(_KM),
        "qg": np.zeros(_KM),
        "tz": 290.0 + 5.0 * np.sin(0.2 * k),
        "den": 1.2 - 0.7 * (k - 1) / (_KM - 1),
        "dp": 1000.0 + 50.0 * k,
        "ccn": np.full(_KM, 100.0),
        "c_praut": np.full(_KM, 1.0e-3),
        "vtr": np.zeros(_KM),
        "m1_rain": np.zeros(_KM),
        "w1": np.ones(_KM),
    }
    a["denfac"] = np.sqrt(1.2 / a["den"])
    a["dz"] = -(a["dp"] / (a["den"] * 9.80665))
    return {name: v.astype(np.float32) for name, v in a.items()}


def test_fv3_warm_rain(tmp_path):
    src = (_HERE / "warm_rain.f90").read_text()

    sdfg = build_sdfg(src, tmp_path / "sdfg", name="warm_rain", entry=_ENTRY).build()
    ref = f2py_compile(src, tmp_path / "ref", f"fv3_ref_{tmp_path.name}")

    scalars = dict(dt=np.float32(150.0), rh_rain=np.float32(0.7), h_var=np.float32(0.2))
    base = _column()

    # f2py reference: km is optional (derived from dp's shape), r1 is returned as the
    # intent(out) value, inout arrays are updated in place. Pass everything by keyword.
    rkw = {n: base[n].copy() for n in (*_IN, *_INOUT)}
    r1_ref = ref.warm_rain_mod.warm_rain_driver(
        dt=scalars["dt"], rh_rain=scalars["rh_rain"], h_var=scalars["h_var"], **rkw
    )

    # Bridge SDFG: km is a free symbol; saturation tables + lazy-init flag are kernel-written
    # globals surfaced as inout args -- pass module defaults, qsmith_init_w fills them on first call.
    skw = {n: base[n].copy() for n in (*_IN, *_INOUT)}
    r1_out = np.zeros(1, dtype=np.float32)
    sdfg(
        km=np.int32(_KM),
        dt=scalars["dt"],
        rh_rain=scalars["rh_rain"],
        h_var=scalars["h_var"],
        r1=r1_out,
        tablew=np.zeros(_QS_LENGTH, dtype=np.float32, order="F"),
        desw=np.zeros(_QS_LENGTH, dtype=np.float32, order="F"),
        tables_are_initialized=np.array([0], dtype=np.uint32),
        **skw,
    )

    # rtol 1e-5 holds everywhere except m1_rain (float32 prefix-sum whose round-off is
    # ~7e-5 relative but ~2e-6 absolute); atol 5e-6 covers it without loosening the relative check.
    np.testing.assert_allclose(r1_out[0], r1_ref, rtol=1e-5, atol=5e-6)
    for name in _INOUT:
        np.testing.assert_allclose(skw[name], rkw[name], rtol=1e-5, atol=5e-6, err_msg=f"mismatch in {name}")


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__]))
