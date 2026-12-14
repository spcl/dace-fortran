# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""E2e numerical correctness for the AoS-of-pointer-records lift.

Each probe under ``tests/aos_pointer_records/`` builds an SDFG via the bridge
and an f2py reference from the same source, runs both with seeded random
inputs, and asserts OUTPUT arrays match elementwise. Regression gate for
``hlfir-lift-aos-pointer-records``.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import dace_fortran
from tests._helpers import import_extension

_HERE = Path(__file__).resolve().parent


def _f2py(src: Path, out_dir: Path, mod_name: str, *, kind_map: dict | None = None):
    """Compile ``src`` via ``numpy.f2py`` and import the resulting module.

    ``kind_map`` writes a ``.f2py_f2cmap`` for symbolic kind aliases (``wp``, ``JPRB``) f2py can't resolve itself.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    if kind_map:
        # f2py reads .f2py_f2cmap from cwd; maps Fortran TypeName -> {kind_alias: ctype}.
        as_dict = {"real": dict(kind_map.items())}
        (out_dir / ".f2py_f2cmap").write_text(repr(as_dict))
    subprocess.check_call([sys.executable, "-m", "numpy.f2py", "-c", str(src), "-m", mod_name, "--quiet"], cwd=out_dir)
    return import_extension(out_dir, mod_name)


def _sdfg(src_text: str, out_dir: Path, entry: str, name: str):
    sdfg = dace_fortran.build_sdfg(src_text, out_dir=str(out_dir), entry=entry, name=name)
    sdfg.validate()
    return sdfg


def test_single_pointer_member_numerical(tmp_path):
    """``q(c)%x => target_c; out = q(1)%x + q(2)%x`` matches gfortran."""
    src_path = _HERE / "aos_single_pointer_member_probe.f90"
    src_text = src_path.read_text()

    mod = _f2py(src_path, tmp_path / "ref", "single_ref")
    sdfg = _sdfg(src_text, tmp_path / "sdfg", "m::run", "run")

    rng = np.random.default_rng(0)
    n, k = 8, 6
    qa = np.asfortranarray(rng.standard_normal((n, k)))
    qb = np.asfortranarray(rng.standard_normal((n, k)))
    qsum_sdfg = np.zeros((n, k), order="F")

    qsum_ref = mod.m.run(qa.copy(order="F"), qb.copy(order="F"))
    sdfg(n=np.int32(n), k=np.int32(k), qa=qa.copy(order="F"), qb=qb.copy(order="F"), qsum=qsum_sdfg)
    np.testing.assert_allclose(qsum_sdfg, qsum_ref, rtol=1e-12, atol=1e-12)


def test_write_through_pointer_numerical(tmp_path):
    """Writes through ``q(c)%x`` propagate back to the targets after lift."""
    src_path = _HERE / "aos_write_through_pointer_probe.f90"
    src_text = src_path.read_text()
    mod = _f2py(src_path, tmp_path / "ref", "write_ref")
    sdfg = _sdfg(src_text, tmp_path / "sdfg", "m::run", "run")

    rng = np.random.default_rng(1)
    n, k = 5, 7
    qa = np.asfortranarray(rng.standard_normal((n, k)))
    qb = np.asfortranarray(rng.standard_normal((n, k)))
    qa_ref, qb_ref = qa.copy(order="F"), qb.copy(order="F")
    qa_sdfg, qb_sdfg = qa.copy(order="F"), qb.copy(order="F")

    mod.m.run(qa_ref, qb_ref)
    sdfg(n=np.int32(n), k=np.int32(k), qa=qa_sdfg, qb=qb_sdfg)
    np.testing.assert_allclose(qa_sdfg, qa_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(qb_sdfg, qb_ref, rtol=1e-12, atol=1e-12)


def test_target_and_alias_stay_coherent_numerical(tmp_path):
    """A pointer target read or written directly while ``q(c)%x`` points at it agrees with the alias.

    Covers a write through the alias read through the target, the reverse, and a whole-array write to the target
    read through the alias.  The reference is spelled out in numpy, since the values the source must produce are
    simple and the check does not depend on a Fortran build.
    """
    src_text = (_HERE / "aos_alias_coherence_probe.f90").read_text()
    sdfg = _sdfg(src_text, tmp_path / "sdfg", "m::run", "run")

    rng = np.random.default_rng(4)
    n, k = 6, 5
    qv0 = np.asfortranarray(rng.standard_normal((n, k)))
    qc0 = np.asfortranarray(rng.standard_normal((n, k)))
    qv, qc = qv0.copy(order="F"), qc0.copy(order="F")
    t, u = np.zeros((n, k), order="F"), np.zeros((n, k), order="F")

    sdfg(n=np.int32(n), k=np.int32(k), qv=qv, qc=qc, t=t, u=u)

    np.testing.assert_allclose(t, 2.0 * (qv0 + 1.0), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(qc, qc0 + 5.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(qv, 3.0 * (qv0 + 1.0), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(u, (qc0 + 5.0) + 3.0 * (qv0 + 1.0), rtol=1e-12, atol=1e-12)


def test_assumed_shape_target_numerical(tmp_path):
    """Assumed-shape pointer targets (``q(iqx)%x => t(:,:)``): gather temp's
    extents come from ``fir.box_dims``.  Regression: unbound extents used to
    default to 1 at call time, under-allocating and overflowing the heap."""
    src_path = _HERE / "aos_assumed_shape_target_probe.f90"
    src_text = src_path.read_text()
    sdfg = _sdfg(src_text, tmp_path / "sdfg", "m::run", "run")

    # Pure runtime-indexed select; reference is just the ix-th input (f2py
    # can't wrap the assumed-shape dummies this probe needs for fir.box_dims).
    rng = np.random.default_rng(3)
    n, k = 7, 5
    targets = [np.asfortranarray(rng.standard_normal((n, k))) for _ in range(4)]
    for ix in (1, 2, 3, 4):
        out_sdfg = np.zeros((n, k), order="F")
        sdfg(
            ix=np.int32(ix),
            qa=targets[0].copy(order="F"),
            qb=targets[1].copy(order="F"),
            qc=targets[2].copy(order="F"),
            qd=targets[3].copy(order="F"),
            out=out_sdfg,
        )
        np.testing.assert_allclose(out_sdfg, targets[ix - 1], rtol=1e-12, atol=1e-12, err_msg=f"mismatch for ix={ix}")


def test_wp_kind_alias_numerical(tmp_path):
    """``REAL(KIND=wp)`` compiles + runs without pre-resolving ``wp`` -- exercises ``normalize_kind_parameters``."""
    src_path = _HERE / "aos_wp_kind_probe.f90"
    src_text = src_path.read_text()
    # f2py can't evaluate SELECTED_REAL_KIND; tell it wp=double to match the
    # bridge's normalize_kind_parameters default (wp -> 8).
    mod = _f2py(src_path, tmp_path / "ref", "wp_ref", kind_map={"wp": "double"})
    sdfg = _sdfg(src_text, tmp_path / "sdfg", "m::run", "run")

    rng = np.random.default_rng(2)
    n, k = 6, 4
    qa = np.asfortranarray(rng.standard_normal((n, k)))
    qb = np.asfortranarray(rng.standard_normal((n, k)))
    qsum_sdfg = np.zeros((n, k), order="F")

    qsum_ref = mod.m.run(qa.copy(order="F"), qb.copy(order="F"))
    sdfg(n=np.int32(n), k=np.int32(k), qa=qa.copy(order="F"), qb=qb.copy(order="F"), qsum=qsum_sdfg)
    np.testing.assert_allclose(qsum_sdfg, qsum_ref, rtol=1e-12, atol=1e-12)


# Reproducer: ICON solve_nh at 4+ ranks, ``double free or corruption`` after the halo exchange (ault 933777)
@pytest.mark.extended
def test_targets_of_different_extents_keep_their_own_extents(tmp_path):
    """``f(1)%p => w(4, 6, 3); f(2)%p => z(4, 3:5, 3)``: ``SIZE(f(n)%p, 2)`` is each
    target's own level count, and the update stays inside each target.  The concat
    and every copy used to take ``w``'s extents: ``SIZE(f(2)%p, 2)`` said 6 and the
    copy-out wrote 6 levels into the 3-level ``z``, past its allocation."""
    src_text = (_HERE / "aos_mixed_extent_targets_probe.f90").read_text()
    sdfg = _sdfg(src_text, tmp_path / "sdfg", "m::run", "run")

    rng = np.random.default_rng(5)
    w = np.asfortranarray(rng.standard_normal((4, 6, 3)))
    z = np.asfortranarray(rng.standard_normal((4, 3, 3)))
    w_out, z_out = w.copy(order="F"), z.copy(order="F")
    sizes = np.zeros(2, dtype=np.int32)

    sdfg(w=w_out, z=z_out, nf=np.int32(2), sizes=sizes)

    assert sizes.tolist() == [6, 3]
    np.testing.assert_array_equal(w_out, w + (1000 + np.arange(1, 7))[None, :, None])
    np.testing.assert_array_equal(z_out, z + (2000 + np.arange(1, 4))[None, :, None])

    # The final copy-outs iterate over the shared concat domain and mask each
    # target's tail. Exercise those guards after loop-to-map and map fusion too.
    from dace_fortran.pipelines import optimize

    optimize(
        sdfg,
        verify_inputs={"w": w, "z": z, "nf": np.int32(2), "sizes": np.zeros(2, dtype=np.int32)},
    )
    w_out, z_out = w.copy(order="F"), z.copy(order="F")
    sizes.fill(0)
    sdfg(w=w_out, z=z_out, nf=np.int32(2), sizes=sizes)
    assert sizes.tolist() == [6, 3]
    np.testing.assert_array_equal(w_out, w + (1000 + np.arange(1, 7))[None, :, None])
    np.testing.assert_array_equal(z_out, z + (2000 + np.arange(1, 4))[None, :, None])


# Reproducer: ICON solve_nh build, ``no source for the free symbol 'recv3_dp_d0'`` (ault 933834)
# Reproducer: copy-out at the end of the ``IF (PRESENT(r1))`` block lost the exchange loop's writes (ault 933837)
def test_rebind_to_an_absent_optional_field_is_dropped(tmp_path):
    """``IF (PRESENT(r3)) f(3)%p => r3`` with ``r3`` absent: the branch is dead, so the
    concat must not take ``r3``'s extents.  It used to read them anyway, which left
    ``r3_d0..r3_d2`` as free SDFG symbols nothing could bind."""
    src_text = (_HERE / "aos_optional_targets_probe.f90").read_text()
    sdfg = _sdfg(src_text, tmp_path / "sdfg", "m::run", "run")
    assert not {"r3_d0", "r3_d1", "r3_d2"} & set(sdfg.free_symbols)

    rng = np.random.default_rng(7)
    w, z, rho, ex = (np.asfortranarray(rng.standard_normal(s)) for s in ((4, 6, 3), (4, 3, 3), (4, 5, 3), (4, 5, 3)))
    w_out, z_out, rho_out, ex_out = (a.copy(order="F") for a in (w, z, rho, ex))
    sizes2, sizes3 = np.zeros(2, dtype=np.int32), np.zeros(3, dtype=np.int32)

    sdfg(w=w_out, z=z_out, rho=rho_out, ex=ex_out, sizes2=sizes2, sizes3=sizes3)

    assert sizes2.tolist() == [6, 3]
    assert sizes3.tolist() == [5, 5, 6]
    # ``w`` is field 1 of the first call and field 3 of the second: two rounded adds, in that order.
    k6 = np.arange(1, 7)[None, :, None]
    np.testing.assert_array_equal(w_out, (w + (1000 + k6)) + (3000 + k6))
    np.testing.assert_array_equal(z_out, z + (2000 + np.arange(1, 4))[None, :, None])
    np.testing.assert_array_equal(rho_out, rho + (1000 + np.arange(1, 6))[None, :, None])
    np.testing.assert_array_equal(ex_out, ex + (2000 + np.arange(1, 6))[None, :, None])


if __name__ == "__main__":
    import tempfile

    for test in (
        test_single_pointer_member_numerical,
        test_write_through_pointer_numerical,
        test_target_and_alias_stay_coherent_numerical,
        test_assumed_shape_target_numerical,
        test_wp_kind_alias_numerical,
        test_targets_of_different_extents_keep_their_own_extents,
        test_rebind_to_an_absent_optional_field_is_dropped,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            test(Path(tmp))
