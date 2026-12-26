# Copyright 2025-2026 ETH Zurich and the dace-fortran authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
"""FFT grid-to-grid interpolation library node, after Quantum ESPRESSO's ``fft_interpolate``: FFT, pad or truncate
the spectrum keeping the low and high frequency bins, inverse FFT.
"""

from __future__ import annotations

import copy
import itertools
import math
from collections.abc import Sequence
from enum import Enum
from typing import Any, ClassVar, NamedTuple, cast

import dace
import dace.library
import dace.properties
import numpy as np
from dace import SDFG, Memlet, SDFGState, dtypes, nodes
from dace import transformation as xf
from dace.libraries.fft.environments import FFTW3
from dace.libraries.fft.nodes import FFT, IFFT

from dace_fortran.dace_types import MapRanges, library_node, register_expansion


@library_node
class FFTInterpolate(nodes.LibraryNode):
    """Fourier interpolation of ``_inp`` onto the grid of ``_out``, rank 1 to 3.

    :param name: node name.
    :param dtype_kind: ``"real"`` or ``"complex"``.
    :param schedule: node schedule.
    """

    implementations: ClassVar[dict[str, type]] = {}
    default_implementation = "pure"

    dtype_kind = dace.properties.Property(dtype=str, default="complex", desc="'real' or 'complex'")

    def __init__(
        self, name: str, dtype_kind: str = "complex", schedule: dtypes.ScheduleType | None = None, **kwargs: Any
    ) -> None:
        super().__init__(name, inputs={"_inp"}, outputs={"_out"}, schedule=schedule, **kwargs)
        self.dtype_kind = dtype_kind


class InputOutput(NamedTuple):
    input: str
    output: str


def _get_input_and_output(state: SDFGState, node: nodes.Node) -> InputOutput:
    """Resolve the lib node's IO connector data names."""
    in_edge = next(e for e in state.in_edges(node) if e.dst_conn)
    out_edge = next(e for e in state.out_edges(node) if e.src_conn)
    if in_edge.data.data is None or out_edge.data.data is None:
        raise ValueError(f"FFTInterpolate '{node}': connector carries an empty memlet")
    return InputOutput(in_edge.data.data, out_edge.data.data)


class Half(Enum):
    """One side of an axis' symmetric split: the low frequencies or the high (negative) ones."""

    LOW = "low"
    HIGH = "high"


class Side(Enum):
    """Which grid an index addresses: the input or the output."""

    IN = "in"
    OUT = "out"


class FftwDirection(Enum):
    FORWARD = "FFTW_FORWARD"
    BACKWARD = "FFTW_BACKWARD"


class AxisCut(NamedTuple):
    """Cut points of one axis: ``low + high = min(n_in, n_out)``."""

    low: Any
    high: Any
    n_in: Any
    n_out: Any


def _low_high_per_axis(indesc: dace.data.Data, outdesc: dace.data.Data) -> list[AxisCut]:
    """Cut points per axis with ``low + high = min(n_in, n_out)``, so the Nyquist bin of the longer side is dropped and
    the spectrum stays Hermitian.
    """
    cuts: list[AxisCut] = []
    for nin_d, nout_d in zip(indesc.shape, outdesc.shape, strict=False):
        smaller = min(nin_d, nout_d)
        low_d = (smaller + 1) // 2
        high_d = smaller // 2
        cuts.append(AxisCut(low_d, high_d, nin_d, nout_d))
    return cuts


def _region_index(part_per_axis: Sequence[Half], cuts: Sequence[AxisCut], side: Side, ivars: Sequence[str]) -> str:
    """Build the per-element index string for the copy tasklet."""
    parts = []
    for part, (_low_d, high_d, nin_d, nout_d), iv in zip(part_per_axis, cuts, ivars, strict=False):
        n_d = nin_d if side is Side.IN else nout_d
        if part is Half.LOW:
            parts.append(f"{iv}")
        else:
            parts.append(f"{n_d} - {high_d} + {iv}")
    return ", ".join(parts)


def _full_map(shape: Sequence[Any]) -> tuple[MapRanges, str]:
    """Map ranges over all of ``shape`` and the matching element index."""
    ivars = [f"i{d}" for d in range(len(shape))]
    return {iv: f"0:{size}" for iv, size in zip(ivars, shape, strict=True)}, ", ".join(ivars)


def _add_transform(
    state: SDFGState,
    sdfg: SDFG,
    in_array: str,
    out_array: str,
    shape: Sequence[Any],
    complex_dtype: dtypes.typeclass,
    direction: FftwDirection,
) -> None:
    """Transform ``in_array`` into ``out_array``: DaCe's pure DFT node for rank 1, else an inline FFTW3 tasklet."""
    node: nodes.Node
    if len(shape) == 1:
        node = FFT("fft_inner") if direction is FftwDirection.FORWARD else IFFT("ifft_inner")
        node.implementation = "pure"
        cast(Any, node).factor = 1  # property of dace's FFT node, invisible to type checkers
        in_conn, out_conn = "_inp", "_out"
    else:
        from dace.codegen.targets import cpp  # avoid import loop

        if complex_dtype == dtypes.complex128:
            prefix, complex_t = "fftw_", "fftw_complex"
        else:
            prefix, complex_t = "fftwf_", "fftwf_complex"
        cdims = ", ".join(str(cpp.sym2cpp(s)) for s in shape)
        code = f"""
    {{
        {prefix}plan __plan = {prefix}plan_dft_{len(shape)}d({cdims},
            ({complex_t}*)_fftw_inp, ({complex_t}*)_fftw_out, {direction.value}, FFTW_ESTIMATE);
        {prefix}execute(__plan);
        {prefix}destroy_plan(__plan);
    }}
    """
        # The connectors must not be ``_inp`` / ``_out``, which name arrays of this SDFG.
        in_conn, out_conn = "_fftw_inp", "_fftw_out"
        node = nodes.Tasklet(
            f"fftw3_{direction.value.lower()}",
            inputs={in_conn: dtypes.pointer(complex_dtype)},
            outputs={out_conn: dtypes.pointer(complex_dtype)},
            code=code,
            language=dtypes.Language.CPP,
        )
        node.environments = {cast(Any, FFTW3).full_class_path()}
    state.add_node(node)
    state.add_edge(state.add_read(in_array), None, node, in_conn, Memlet.from_array(in_array, sdfg.arrays[in_array]))
    state.add_edge(
        node, out_conn, state.add_write(out_array), None, Memlet.from_array(out_array, sdfg.arrays[out_array])
    )


@register_expansion(FFTInterpolate, "pure")
class FFTInterpolatePure(xf.ExpandTransformation):
    """Expand into FFT, per-axis symmetric pad / truncate (2**rank regions) and IFFT, normalised to the continuum
    interpolant.
    """

    environments: ClassVar[list[type]] = []

    @staticmethod
    def expansion(
        node: nodes.LibraryNode, parent_state: SDFGState, parent_sdfg: SDFG, *args: Any, **kwargs: Any
    ) -> SDFG:
        assert isinstance(node, FFTInterpolate)
        input_name, output_name = _get_input_and_output(parent_state, node)
        indesc = parent_sdfg.arrays[input_name]
        outdesc = parent_sdfg.arrays[output_name]
        if len(indesc.shape) != len(outdesc.shape):
            raise ValueError(f"FFTInterpolate input/output rank mismatch: {len(indesc.shape)} vs {len(outdesc.shape)}")
        rank = len(indesc.shape)
        if rank not in (1, 2, 3):
            raise NotImplementedError(f"FFTInterpolate pure expansion supports rank 1/2/3 (got {rank})")

        sdfg = SDFG(node.label + "_sdfg")
        in_inner = copy.deepcopy(indesc)
        in_inner.transient = False
        out_inner = copy.deepcopy(outdesc)
        out_inner.transient = False
        sdfg.add_datadesc("_inp", in_inner)
        sdfg.add_datadesc("_out", out_inner)

        # ``dtypes.complex128`` / ``complex64`` are declared as array classes for annotations; build the typeclass.
        complex_dtype = dtypes.typeclass(
            np.complex128 if indesc.dtype in (dtypes.float64, dtypes.complex128) else np.complex64
        )

        in_shape = list(indesc.shape)
        out_shape = list(outdesc.shape)
        in_size = math.prod(in_shape)

        sdfg.add_transient("__inp_c", in_shape, complex_dtype)
        sdfg.add_transient("__inp_spec", in_shape, complex_dtype)
        sdfg.add_transient("__padded_spec", out_shape, complex_dtype)
        sdfg.add_transient("__out_c", out_shape, complex_dtype)

        st_init = sdfg.add_state("s_init")
        st_fft = sdfg.add_state_after(st_init, "s_fft")

        # 1. Zero the padded spectrum.
        zero_ranges, zero_index = _full_map(out_shape)
        st_init.add_mapped_tasklet(
            "zero_spec",
            zero_ranges,
            {},
            "__z = 0",
            {"__z": Memlet(f"__padded_spec[{zero_index}]")},
            external_edges=True,
        )

        # 2. Cast input to complex.
        cast_ranges, cast_index = _full_map(in_shape)
        st_fft.add_mapped_tasklet(
            "cast_inp",
            cast_ranges,
            {"__x": Memlet(f"_inp[{cast_index}]")},
            "__y = __x",
            {"__y": Memlet(f"__inp_c[{cast_index}]")},
            external_edges=True,
        )

        # 3. FFT on the input grid.
        _add_transform(st_fft, sdfg, "__inp_c", "__inp_spec", in_shape, complex_dtype, FftwDirection.FORWARD)

        # 4. Symmetric-split spectrum copy: one copy tasklet per 'low'/'high'
        # combination across the rank axes (2**rank regions total).
        cuts = _low_high_per_axis(indesc, outdesc)
        prev_state = st_fft
        for combo in itertools.product(tuple(Half), repeat=rank):
            # A zero-width cut on any axis means an empty region; skip it.
            if any(
                (part is Half.LOW and low_d == 0) or (part is Half.HIGH and high_d == 0)
                for part, (low_d, high_d, _, _) in zip(combo, cuts, strict=False)
            ):
                continue
            st_copy = sdfg.add_state_after(prev_state, "s_copy_" + "".join(p.value[0] for p in combo))
            ivars = [f"j{d}" for d in range(rank)]
            ranges: MapRanges = {
                iv: f"0:{cut.low if part is Half.LOW else cut.high}"
                for part, cut, iv in zip(combo, cuts, ivars, strict=True)
            }
            in_idx = _region_index(combo, cuts, Side.IN, ivars)
            out_idx = _region_index(combo, cuts, Side.OUT, ivars)
            st_copy.add_mapped_tasklet(
                f"copy_spec_{''.join(p.value[0] for p in combo)}",
                ranges,
                {"__x": Memlet(f"__inp_spec[{in_idx}]")},
                "__y = __x",
                {"__y": Memlet(f"__padded_spec[{out_idx}]")},
                external_edges=True,
            )
            prev_state = st_copy

        # 5. IFFT on the output grid, un-normalised: the 1/Nin scaling is applied in the finalize state.
        st_ifft_state = sdfg.add_state_after(prev_state, "s_ifft")
        _add_transform(
            st_ifft_state, sdfg, "__padded_spec", "__out_c", out_shape, complex_dtype, FftwDirection.BACKWARD
        )

        # 6. Project to output dtype and apply 1/Nin scaling.
        st_finalize = sdfg.add_state_after(st_ifft_state, "s_finalize")
        fin_ranges, fin_index = _full_map(out_shape)
        is_real = node.dtype_kind == "real"
        inv_nin_expr = f"(1.0 / ({in_size}))"
        if is_real:
            tasklet = nodes.Tasklet(
                "cast_out_real",
                inputs={"__x"},
                outputs={"__y"},
                code=f"__y = (__x * {inv_nin_expr}).real();",
                language=dtypes.Language.CPP,
            )
            map_entry, map_exit = st_finalize.add_map("cast_real_map", fin_ranges)
            st_finalize.add_node(tasklet)
            st_finalize.add_memlet_path(
                st_finalize.add_read("__out_c"),
                map_entry,
                tasklet,
                dst_conn="__x",
                memlet=Memlet(f"__out_c[{fin_index}]"),
            )
            st_finalize.add_memlet_path(
                tasklet, map_exit, st_finalize.add_write("_out"), src_conn="__y", memlet=Memlet(f"_out[{fin_index}]")
            )
        else:
            st_finalize.add_mapped_tasklet(
                "cast_out_complex",
                fin_ranges,
                {"__x": Memlet(f"__out_c[{fin_index}]")},
                f"__y = __x * {inv_nin_expr}",
                {"__y": Memlet(f"_out[{fin_index}]")},
                external_edges=True,
            )
        return sdfg
