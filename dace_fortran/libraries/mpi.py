# Copyright 2026 ETH Zurich and the dace-fortran authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""MPI library nodes whose Fortran counts are explicit runtime operands."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import dace
import dace.library
from dace.codegen.targets.cpp import sym2cpp
from dace.libraries.comm import environments, utils
from dace.libraries.comm.nodes.abort import Abort, ExpandAbortMPI
from dace.libraries.comm.nodes.allreduce import Allreduce, ExpandAllreduceMPI
from dace.libraries.comm.nodes.alltoall import Alltoall
from dace.libraries.comm.nodes.barrier import Barrier, ExpandBarrierMPI
from dace.libraries.comm.nodes.bcast import Bcast, ExpandBcastMPI
from dace.libraries.comm.nodes.comm_rank import CommRank, ExpandCommRankMPI
from dace.libraries.comm.nodes.comm_size import CommSize, ExpandCommSizeMPI
from dace.libraries.comm.nodes.comm_split import CommSplit, ExpandCommSplitMPI
from dace.libraries.comm.nodes.gather import Gather
from dace.libraries.comm.nodes.irecv import ExpandIrecvMPI, Irecv
from dace.libraries.comm.nodes.isend import ExpandIsendMPI, Isend
from dace.libraries.comm.nodes.node import (
    comm_tasklet,
    gpu_buffers_ready,
    in_place,
    mpi_collective,
    mpi_communicator,
    mpi_request_connector,
    mpi_vector_datatype,
)
from dace.libraries.comm.nodes.recv import ExpandRecvMPI, Recv
from dace.libraries.comm.nodes.reduce import ExpandReduceMPI, Reduce
from dace.libraries.comm.nodes.send import ExpandSendMPI, Send
from dace.libraries.comm.nodes.wait import Wait, Waitall
from dace.sdfg.nodes import CodeBlock, LibraryNode, Tasklet
from dace.sdfg.sdfg import SDFG
from dace.sdfg.state import SDFGState
from dace.transformation.transformation import ExpandTransformation


def _capture_return_code(tasklet: Tasklet, operation: str) -> Tasklet:
    """Assign one generated C MPI call's return code to the ``_ierr`` output."""
    code = tasklet.code.as_string
    call = operation + "("
    if code.count(call) != 1:
        raise RuntimeError(f"Fortran {operation}: expected exactly one generated C call")
    tasklet.code = CodeBlock(code.replace(call, f"_ierr = {call}", 1), tasklet.language)
    return tasklet


def _replace_count_argument(tasklet: Tasklet, operation: str, position: int) -> Tasklet:
    """Replace a stock expansion's descriptor-derived count with the explicit ``_count`` connector value."""
    code = tasklet.code.as_string
    call = operation + "("
    if code.count(call) != 1:
        raise RuntimeError(f"Fortran {operation}: expected exactly one generated C call")
    begin = code.index(call) + len(call)
    while position:
        begin = code.index(",", begin) + 1
        position -= 1
    end = code.index(",", begin)
    tasklet.code = CodeBlock(code[:begin] + " int(_count)" + code[end:], tasklet.language)
    return tasklet


def _with_return_code(expand: Callable[..., Tasklet], operation: str, *args: Any, **kwargs: Any) -> Tasklet:
    return _capture_return_code(expand(*args, **kwargs), operation)


def _reject_noncontiguous_buffers(node: Any, parent_sdfg: SDFG, parent_state: SDFGState) -> None:
    """Stock copy-back cannot preserve outputs that MPI leaves wholly or partially unwritten."""
    for edge in parent_state.all_edges(node):
        if edge.dst_conn != "_inbuffer" and edge.src_conn != "_outbuffer":
            continue
        if not in_place(parent_sdfg, parent_state, edge, node):
            raise NotImplementedError(
                f"MPI {type(node).__name__}: non-contiguous collective buffers are unsupported; "
                "copy them to an explicit contiguous section"
            )


class EmptyMessage:
    """A point-to-point node whose empty buffer needs no derived datatype: no element is transferred, and DaCe derives
    the vector's extents by dividing by the empty size (NaN)."""

    def validate(self, sdfg: SDFG, state: SDFGState) -> Any:
        buffer_info, *operands = cast(Any, super()).validate(sdfg, state)
        (edge,) = [e for e in state.all_edges(cast(Any, self)) if "_buffer" in (e.src_conn, e.dst_conn)]
        if (cast(Any, edge.data.subset).num_elements_exact() == 0) == True:  # noqa: E712 (symbolic comparison)
            buffer_info = (*buffer_info[:3], None)
        return (buffer_info, *operands)


@dace.library.expansion
class ExpandFortranStockMPI(ExpandTransformation):
    """A stock MPI expansion plus the Fortran error result required by the original call."""

    environments = [environments.mpi.MPI]

    @staticmethod
    def expansion(
        node: Any,
        parent_state: SDFGState,
        parent_sdfg: SDFG,
        n: Any = None,
        **kwargs: Any,
    ) -> Tasklet:
        _reject_noncontiguous_buffers(node, parent_sdfg, parent_state)
        args = (node, parent_state, parent_sdfg)
        options = {"n": n, **kwargs}

        def stock(expand: Callable[..., Tasklet], operation: str, count_position: int) -> Tasklet:
            tasklet = _with_return_code(expand, operation, *args, **options)
            if "_count" in node.in_connectors:
                return _replace_count_argument(tasklet, operation, count_position)
            return tasklet

        if isinstance(node, Send):
            return stock(ExpandSendMPI.expansion, "MPI_Send", 1)
        if isinstance(node, Recv):
            return stock(ExpandRecvMPI.expansion, "MPI_Recv", 1)
        if isinstance(node, Isend):
            return stock(ExpandIsendMPI.expansion, "MPI_Isend", 1)
        if isinstance(node, Irecv):
            return stock(ExpandIrecvMPI.expansion, "MPI_Irecv", 1)
        if isinstance(node, Allreduce):
            return stock(ExpandAllreduceMPI.expansion, "MPI_Allreduce", 2)
        if isinstance(node, Reduce):
            return stock(ExpandReduceMPI.expansion, "MPI_Reduce", 2)
        if isinstance(node, Bcast):
            return stock(ExpandBcastMPI.expansion, "MPI_Bcast", 1)
        if isinstance(node, Barrier):
            return _with_return_code(ExpandBarrierMPI.expansion, "MPI_Barrier", *args, **options)
        if isinstance(node, CommRank):
            return _with_return_code(ExpandCommRankMPI.expansion, "MPI_Comm_rank", *args, **options)
        if isinstance(node, CommSize):
            return _with_return_code(ExpandCommSizeMPI.expansion, "MPI_Comm_size", *args, **options)
        if isinstance(node, CommSplit):
            return _with_return_code(ExpandCommSplitMPI.expansion, "MPI_Comm_split", *args, **options)
        if isinstance(node, Abort):
            return _with_return_code(ExpandAbortMPI.expansion, "MPI_Abort", *args, **options)
        raise NotImplementedError(f"No stock Fortran MPI expansion for {type(node).__name__}")


@dace.library.expansion
class ExpandFortranSendMPI(ExpandTransformation):
    environments = [environments.mpi.MPI]

    @staticmethod
    def expansion(
        node: LibraryNode,
        parent_state: SDFGState,
        parent_sdfg: SDFG,
        n: Any = None,
        **kwargs: Any,
    ) -> Tasklet:
        assert isinstance(node, FortranSend)
        if "_count" not in node.in_connectors:
            return _with_return_code(
                ExpandSendMPI.expansion, "MPI_Send", node, parent_state, parent_sdfg, n=n, **kwargs
            )
        (buffer, _, _, ddt), _, _ = node.validate(parent_sdfg, parent_state)
        assert buffer is not None
        mpi_dtype = utils.MPI_DDT(buffer.dtype.base_type)
        vector_code, mpi_dtype, _, free = mpi_vector_datatype(ddt, mpi_dtype, "int(_count)")
        code = gpu_buffers_ready(node, parent_sdfg, parent_state) + vector_code
        code += f"""
            _ierr = MPI_Send(_buffer, int(_count), {mpi_dtype}, int(_dest), int(_tag),
                     {mpi_communicator(node, parent_state)});
            """
        code += free
        return comm_tasklet(node, parent_state, code)


@dace.library.node
class FortranSend(EmptyMessage, Send):
    implementations = {"MPI": ExpandFortranSendMPI}


@dace.library.node
class FortranIsend(EmptyMessage, Isend):
    implementations = {"MPI": ExpandFortranStockMPI}


@dace.library.node
class FortranIrecv(EmptyMessage, Irecv):
    implementations = {"MPI": ExpandFortranStockMPI}


@dace.library.node
class FortranAllreduce(Allreduce):
    implementations = {"MPI": ExpandFortranStockMPI}


@dace.library.node
class FortranReduce(Reduce):
    implementations = {"MPI": ExpandFortranStockMPI}


@dace.library.node
class FortranBcast(Bcast):
    implementations = {"MPI": ExpandFortranStockMPI}


@dace.library.node
class FortranBarrier(Barrier):
    implementations = {"MPI": ExpandFortranStockMPI}


def _write_through(node: LibraryNode, state: SDFGState, sdfg: SDFG, connector: str) -> None:
    """Make ``connector`` a pointer, so an expansion that writes it only on success leaves the old value otherwise: DaCe
    copies a value connector back even when the code did not write it."""
    (edge,) = [e for e in state.out_edges(node) if e.src_conn == connector]
    name = edge.data.data
    if name is None:
        raise ValueError(f"MPI output {connector} has no Fortran data container")
    node.out_connectors = {**node.out_connectors, connector: dace.pointer(sdfg.arrays[name].dtype)}


@dace.library.expansion
class ExpandFortranCommRankMPI(ExpandCommRankMPI):
    @staticmethod
    def expansion(node: Any, parent_state: SDFGState, parent_sdfg: SDFG, n: Any = None, **kwargs: Any) -> Tasklet:
        node.validate(parent_sdfg, parent_state)
        code = f"""
            int __rank;
            _ierr = MPI_Comm_rank({mpi_communicator(node, parent_state)}, &__rank);
            if (_ierr == MPI_SUCCESS) _rank[0] = __rank;
            """
        _write_through(node, parent_state, parent_sdfg, "_rank")
        return comm_tasklet(node, parent_state, code)


@dace.library.node
class FortranCommRank(CommRank):
    implementations = {"MPI": ExpandFortranCommRankMPI}


@dace.library.expansion
class ExpandFortranCommSizeMPI(ExpandCommSizeMPI):
    @staticmethod
    def expansion(node: Any, parent_state: SDFGState, parent_sdfg: SDFG, n: Any = None, **kwargs: Any) -> Tasklet:
        node.validate(parent_sdfg, parent_state)
        code = f"""
            int __size;
            _ierr = MPI_Comm_size({mpi_communicator(node, parent_state)}, &__size);
            if (_ierr == MPI_SUCCESS) _size[0] = __size;
            """
        _write_through(node, parent_state, parent_sdfg, "_size")
        return comm_tasklet(node, parent_state, code)


@dace.library.node
class FortranCommSize(CommSize):
    implementations = {"MPI": ExpandFortranCommSizeMPI}


@dace.library.expansion
class ExpandFortranCommSplitMPI(ExpandCommSplitMPI):
    @staticmethod
    def expansion(node: Any, parent_state: SDFGState, parent_sdfg: SDFG, n: Any = None, **kwargs: Any) -> Tasklet:
        node.validate(parent_sdfg, parent_state)
        code = f"""
            MPI_Comm __newcomm;
            _ierr = MPI_Comm_split({mpi_communicator(node, parent_state)}, int(_color), int(_key), &__newcomm);
            if (_ierr == MPI_SUCCESS) _newcomm[0] = (long long)(__newcomm);
            """
        _write_through(node, parent_state, parent_sdfg, "_newcomm")
        return comm_tasklet(node, parent_state, code)


@dace.library.node
class FortranCommSplit(CommSplit):
    implementations = {"MPI": ExpandFortranCommSplitMPI}


@dace.library.expansion
class ExpandFortranAbortMPI(ExpandAbortMPI):
    @staticmethod
    def expansion(node: Any, parent_state: SDFGState, parent_sdfg: SDFG, n: Any = None, **kwargs: Any) -> Tasklet:
        return _with_return_code(ExpandAbortMPI.expansion, "MPI_Abort", node, parent_state, parent_sdfg, n=n, **kwargs)


@dace.library.node
class FortranAbort(Abort):
    implementations = {"MPI": ExpandFortranAbortMPI}


@dace.library.expansion
class ExpandFortranAlltoallMPI(ExpandTransformation):
    environments = [environments.mpi.MPI]

    @staticmethod
    def expansion(
        node: LibraryNode,
        parent_state: SDFGState,
        parent_sdfg: SDFG,
        n: Any = None,
        **kwargs: Any,
    ) -> Any:
        assert isinstance(node, FortranAlltoall)
        node.validate_nonblocking(parent_sdfg, parent_state)
        _reject_noncontiguous_buffers(node, parent_sdfg, parent_state)
        (inbuffer, _), (outbuffer, _) = node.validate(parent_sdfg, parent_state)
        assert inbuffer is not None and outbuffer is not None
        if inbuffer.dtype.veclen > 1 or outbuffer.dtype.veclen > 1:
            raise NotImplementedError("MPI_Alltoall vector-element buffers are unsupported")
        code = gpu_buffers_ready(node, parent_sdfg, parent_state)
        code += mpi_collective(
            node,
            "Alltoall",
            f"_inbuffer, int(_sendcount), {utils.MPI_DDT(inbuffer.dtype.base_type)}, "
            f"_outbuffer, int(_recvcount), {utils.MPI_DDT(outbuffer.dtype.base_type)}, "
            f"{mpi_communicator(node, parent_state)}",
        )
        return _capture_return_code(mpi_request_connector(comm_tasklet(node, parent_state, code)), "MPI_Alltoall")


@dace.library.node
class FortranAlltoall(Alltoall):
    implementations = {"MPI": ExpandFortranAlltoallMPI}

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.add_in_connector("_sendcount", dace.int32)
        self.add_in_connector("_recvcount", dace.int32)


@dace.library.expansion
class ExpandFortranGatherMPI(ExpandTransformation):
    environments = [environments.mpi.MPI]

    @staticmethod
    def expansion(
        node: LibraryNode,
        parent_state: SDFGState,
        parent_sdfg: SDFG,
        n: Any = None,
        **kwargs: Any,
    ) -> Any:
        assert isinstance(node, FortranGather)
        _reject_noncontiguous_buffers(node, parent_sdfg, parent_state)
        (inbuffer, _), (outbuffer, _), _ = node.validate(parent_sdfg, parent_state)
        assert inbuffer is not None and outbuffer is not None
        if inbuffer.dtype.veclen > 1 or outbuffer.dtype.veclen > 1:
            raise NotImplementedError("MPI_Gather vector-element buffers are unsupported")
        code = gpu_buffers_ready(node, parent_sdfg, parent_state)
        code += f"""
            _ierr = MPI_Gather(_inbuffer, int(_sendcount), {utils.MPI_DDT(inbuffer.dtype.base_type)},
                       _outbuffer, int(_recvcount), {utils.MPI_DDT(outbuffer.dtype.base_type)},
                       int(_root), {mpi_communicator(node, parent_state)});
            """
        return comm_tasklet(node, parent_state, code)


@dace.library.node
class FortranGather(Gather):
    implementations = {"MPI": ExpandFortranGatherMPI}

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.add_in_connector("_sendcount", dace.int32)
        self.add_in_connector("_recvcount", dace.int32)


def _status_assignments(node: Recv | Wait | Waitall, parent_sdfg: SDFG, parent_state: SDFGState, count: Any = 1) -> str:
    """Convert C receive statuses to the actual Fortran array's strides."""
    status_edges = [e for e in parent_state.out_edges(node) if e.src_conn == "_status"]
    if not status_edges:
        return ""
    if len(status_edges) != 1:
        raise ValueError("MPI receive has multiple Fortran status outputs")
    name = status_edges[0].data.data
    if name is None:
        raise ValueError("MPI status output has no Fortran data container")
    shape = parent_sdfg.arrays[name].shape
    stride = sym2cpp(shape[0]) if len(shape) == 2 else "MPI_F_STATUS_SIZE"
    if count == 1:
        status = "&_s[0]" if isinstance(node, Waitall) else "&_s"
        assignments = f"MPI_Status_c2f({status}, _status);"
    else:
        assignments = f"""
            for (int __i = 0; __i < int({sym2cpp(count)}); ++__i)
                MPI_Status_c2f(&_s[__i], _status + __i * int({stride}));
            """
    if isinstance(node, Waitall):
        return f"if (_ierr == MPI_SUCCESS || _ierr == MPI_ERR_IN_STATUS) {{ {assignments} }}"
    # A truncation is a completed receive: its source and tag remain defined. Call-setup failures do not define _s.
    return f"if (_ierr == MPI_SUCCESS || _ierr == MPI_ERR_TRUNCATE) {{ {assignments} }}"


@dace.library.expansion
class ExpandFortranRecvMPI(ExpandTransformation):
    environments = [environments.mpi.MPI]

    @staticmethod
    def expansion(
        node: LibraryNode,
        parent_state: SDFGState,
        parent_sdfg: SDFG,
        n: Any = None,
        **kwargs: Any,
    ) -> Any:
        assert isinstance(node, FortranRecv)
        buffer_info = node.validate(parent_sdfg, parent_state)[0]
        buffer, count_str, ddt = buffer_info[0], buffer_info[1], buffer_info[3]
        assert buffer is not None
        if "_count" in node.in_connectors:
            count_str = "int(_count)"
        vector_code, mpi_dtype, count_str, free = mpi_vector_datatype(
            ddt, utils.MPI_DDT(buffer.dtype.base_type), count_str
        )
        code = gpu_buffers_ready(node, parent_sdfg, parent_state) + vector_code
        received = ""
        if "_received" in node.out_connectors:
            received = f"""
            _received = 0;
            if (_ierr == MPI_SUCCESS || _ierr == MPI_ERR_TRUNCATE) MPI_Get_count(&_s, {mpi_dtype}, &_received);
            """
        code += f"""
            MPI_Status _s;
            _ierr = MPI_Recv(_buffer, {count_str}, {mpi_dtype}, int(_src), int(_tag),
                     {mpi_communicator(node, parent_state)}, &_s);
            {received}
            {_status_assignments(node, parent_sdfg, parent_state)}
            {free}
            """
        return comm_tasklet(node, parent_state, code)


@dace.library.node
class FortranRecv(EmptyMessage, Recv):
    implementations = {"MPI": ExpandFortranRecvMPI}

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.add_out_connector("_status", dace.pointer(dace.int32))
        self.add_out_connector("_received", dace.int32)


@dace.library.expansion
class ExpandFortranWaitMPI(ExpandTransformation):
    environments = [environments.mpi.MPI]

    @staticmethod
    def expansion(
        node: LibraryNode,
        parent_state: SDFGState,
        parent_sdfg: SDFG,
        n: Any = None,
        **kwargs: Any,
    ) -> Any:
        assert isinstance(node, FortranWait)
        node.validate(parent_sdfg, parent_state)
        code = f"""
            MPI_Status _s;
            _ierr = MPI_Wait(_request, &_s);
            {_status_assignments(node, parent_sdfg, parent_state)}
            """
        tasklet = comm_tasklet(node, parent_state, code)
        tasklet.in_connectors = {
            c: (dace.pointer(dace.dtypes.opaque("MPI_Request")) if c == "_request" else t)
            for c, t in tasklet.in_connectors.items()
        }
        return tasklet


@dace.library.node
class FortranWait(Wait):
    implementations = {"MPI": ExpandFortranWaitMPI}


@dace.library.expansion
class ExpandFortranWaitallMPI(ExpandTransformation):
    environments = [environments.mpi.MPI]

    @staticmethod
    def expansion(
        node: LibraryNode,
        parent_state: SDFGState,
        parent_sdfg: SDFG,
        n: Any = None,
        **kwargs: Any,
    ) -> Any:
        assert isinstance(node, FortranWaitall)
        node.validate(parent_sdfg, parent_state)
        count = "_count"
        code = f"""
            int __n = int(_count);
            auto _s = std::vector<MPI_Status>(__n > 0 ? __n : 0);
            _ierr = MPI_Waitall(__n, _request, _s.data());
            {_status_assignments(node, parent_sdfg, parent_state, count)}
            """
        tasklet = comm_tasklet(node, parent_state, code)
        tasklet.in_connectors = {
            c: (dace.pointer(dace.dtypes.opaque("MPI_Request")) if c == "_request" else t)
            for c, t in tasklet.in_connectors.items()
        }
        return tasklet


@dace.library.node
class FortranWaitall(Waitall):
    implementations = {"MPI": ExpandFortranWaitallMPI}

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.add_in_connector("_count", dace.int32)
