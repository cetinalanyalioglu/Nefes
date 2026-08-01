"""Residual and Jacobian assembly.

Two routines build the nonlinear system the Newton solve drives to zero.

``assemble_residual`` fills the residual vector by walking two families of rows:
the node balances (mass / momentum via the CSR node-edge map) and the edge
transport rows (upwinded advection of ``h_t`` and composition along each edge).

``jacobian_fill`` builds the sparse Jacobian by complex-step differentiation.
Each band-1 unknown belongs on a single edge, so perturbing it only re-recovers
that edge's state and only disturbs the residual rows that read it: the two
endpoint node blocks and the transport rows of the edges sharing those nodes.
Each column recomputes just those rows and scatters ``Im/h`` into the fixed CSC
pattern, keeping assembly cost proportional to the number of nonzeros.
"""

import cython
import numpy as np
import scipy.sparse as sp

from .._backend import jit_kernels
from ..thermo.api import PERFECT_GAS
from ..thermo.kernel import equil_scratch_len
from .recover import ES_MDOT, NS_EST

if not cython.compiled:  # a compiled build cimports these instead
    from ..assembly._prim import kview2, kviewi, kzeros
    from ..elements.kernels import node_donor, node_residual
    from ..thermo.edge_state import KE_STATE_SLOTS
    from .recover import recover_all, recover_edge
    from .smooth import smooth_step

# Complex step perturbation size
CS_H = 1e-30


def assemble_residual(
    edge_model,
    tf,
    ti,
    n_elem,
    x,
    area,
    row_ptr,
    col_edge,
    orient,
    tail_node,
    head_node,
    node_rid,
    npar_f,
    npar_fptr,
    node_row_ptr,
    transport_row0,
    marker_row,
    marker_s,
    eps,
    node_eps,
    eps_fb,
    kappa,
    est,
    R,
    nj_cache,
):
    """Fill the full residual vector R (length n_eq) and the est table."""
    N = node_rid.shape[0]
    E = x.shape[1]
    # refresh every edge's recovered (rho, u, T, c, ...) state into the est table
    recover_all(edge_model, tf, ti, x, area, n_elem, marker_row, est, nj_cache)

    # node balance rows: each node emits its mass / momentum(-pressure) block
    for n in range(N):
        eps_n = node_eps[n] if node_eps[n] >= 0.0 else eps  # per-element smoothing override
        node_residual(
            n, node_rid[n], row_ptr, col_edge, orient, npar_f, npar_fptr, eps_n, eps_fb, kappa, est, R, node_row_ptr
        )

    # advected scalars: band-1 rows 2.. (s=0 is h_t, s>=1 are composition Z_el, marker_s is the marker)
    n_scalars = x.shape[0] - 2
    mdot_e = est[ES_MDOT]
    Hd = kzeros(N, R[0])  # per-node donor value of the current scalar (reused each s)
    for s in range(n_scalars):
        phi_e = x[2 + s]
        # donor value seen at each node (the flux-weighted upstream mix of scalar s)
        for n in range(N):
            Hd[n] = node_donor(
                n, node_rid[n], s, marker_s, row_ptr, col_edge, orient, npar_f, npar_fptr, eps, mdot_e, phi_e
            )
        # transport residual: edge scalar minus its upwind-donor value (0 at solution)
        for e in range(E):
            theta = smooth_step(est[ES_MDOT, e], eps)  # ~1 forward flow, ~0 reversed
            phi_up = theta * Hd[tail_node[e]] + (1.0 - theta) * Hd[head_node[e]]
            R[transport_row0 + s * E + e] = phi_e[e] - phi_up


def _find_slot(c, row, indptr, indices):
    """Binary-search the CSC data index of entry ``(row, c)`` in the fixed pattern."""
    lo = indptr[c]
    hi = indptr[c + 1]
    while lo < hi:
        mid = (lo + hi) // 2
        if indices[mid] < row:
            lo = mid + 1
        else:
            hi = mid
    return lo


def jacobian_fill(
    edge_model,
    tf,
    ti,
    n_elem,
    x,
    area,
    row_ptr,
    col_edge,
    orient,
    tail_node,
    head_node,
    node_rid,
    npar_f,
    npar_fptr,
    node_row_ptr,
    transport_row0,
    marker_row,
    marker_s,
    n_eq,
    indptr,
    indices,
    eps,
    node_eps,
    eps_fb,
    kappa,
    Jdata,
    nj_cache,
):
    """Fill the CSC ``Jdata`` array against the fixed (indptr, indices) pattern."""
    n_solve = x.shape[0]
    E = x.shape[1]
    n_scalars = n_solve - 2  # advected scalars: h_t (s=0) + composition Z_el (s>=1) + marker
    H = CS_H
    has_marker = marker_row >= 0

    # One complex buffer read at the widths this wants, rather than five calls out to
    # numpy: the seeded state, the edge-state table, the residual, and the per-node donor
    # values with the column each was last filled in.
    N_nodes = node_rid.shape[0]
    n_row = x.shape[0]
    cplx = 1j  # names the dtype for the allocator; its value is unused
    at_est = n_row * E
    at_R = at_est + NS_EST * E
    at_donor = at_R + n_eq
    blk = kzeros(at_donor + N_nodes * n_scalars, cplx)
    xc = kview2(blk, 0, n_row, E)
    for r in range(n_row):
        for e in range(E):
            xc[r, e] = x[r, e]
    est = kview2(blk, at_est, NS_EST, E)
    recover_all(edge_model, tf, ti, xc, area, n_elem, marker_row, est, nj_cache)
    Rc = blk[at_R : at_R + n_eq]
    donor_val = kview2(blk, at_donor, N_nodes, n_scalars)
    # A column index is a whole number, so it is read as one off a real buffer of its
    # own.  No column is -1, so the first pass always fills.
    col_block = kzeros(N_nodes, 0.0)
    donor_col = kviewi(col_block, 0, N_nodes)
    for i in range(N_nodes):
        donor_col[i] = -1

    # one complex-step column per (edge e, band-1 unknown v): seed x[v, e] += i*H,
    # re-recover only edge e, then read Im/H off just the rows that edge feeds.
    for e in range(E):
        nt = tail_node[e]
        nh = head_node[e]
        eps_nt = node_eps[nt] if node_eps[nt] >= 0.0 else eps  # per-element smoothing override
        eps_nh = node_eps[nh] if node_eps[nh] >= 0.0 else eps
        # The unseeded state of edge e is the same for every column of the edge, so it is
        # taken once here and copied back after each column instead of being re-recovered.
        est_base = est[:, e].copy()
        for v in range(n_solve):
            c = n_solve * e + v
            xc[v, e] = x[v, e] + 1j * H
            marker = xc[marker_row, e] if has_marker else xc[2, e] * 0.0
            Z_col = xc[3 : 3 + n_elem, e]
            out = est[:, e]
            seed = nj_cache[e]
            recover_edge(edge_model[e], tf, ti, xc[0, e], xc[1, e], xc[2, e], area[e], Z_col, marker, out, seed)

            # (a) the two endpoint node-equation blocks
            node_residual(
                nt,
                node_rid[nt],
                row_ptr,
                col_edge,
                orient,
                npar_f,
                npar_fptr,
                eps_nt,
                eps_fb,
                kappa,
                est,
                Rc,
                node_row_ptr,
            )
            for r in range(node_row_ptr[nt], node_row_ptr[nt + 1]):
                Jdata[_find_slot(c, r, indptr, indices)] = Rc[r].imag / H
            if nh != nt:
                node_residual(
                    nh,
                    node_rid[nh],
                    row_ptr,
                    col_edge,
                    orient,
                    npar_f,
                    npar_fptr,
                    eps_nh,
                    eps_fb,
                    kappa,
                    est,
                    Rc,
                    node_row_ptr,
                )
                for r in range(node_row_ptr[nh], node_row_ptr[nh + 1]):
                    Jdata[_find_slot(c, r, indptr, indices)] = Rc[r].imag / H

            # (b) transport rows of every edge incident to nt or nh (donor coupling),
            #     one set per advected scalar s.  A node's donor value is shared by all of
            #     its incident edges, and every edge here shares an endpoint with nt or nh,
            #     so each (node, scalar) is evaluated once per column and stamped with the
            #     column index instead of being recomputed for every edge that reads it.
            mdot_e = est[ES_MDOT]
            # Two sides, walked by index: written as a loop over a pair, each pass builds
            # a tuple of two boxed integers, and this lies inside the column sweep.
            for side in range(2):
                nd = nt if side == 0 else nh
                for k in range(row_ptr[nd], row_ptr[nd + 1]):
                    e2 = col_edge[k]
                    theta = smooth_step(est[ES_MDOT, e2], eps)
                    n_t = tail_node[e2]
                    n_h = head_node[e2]
                    for end in range(2):
                        nn = n_t if end == 0 else n_h
                        if donor_col[nn] != c:
                            for s in range(n_scalars):
                                phi_c = xc[2 + s]
                                donor_val[nn, s] = node_donor(
                                    nn,
                                    node_rid[nn],
                                    s,
                                    marker_s,
                                    row_ptr,
                                    col_edge,
                                    orient,
                                    npar_f,
                                    npar_fptr,
                                    eps,
                                    mdot_e,
                                    phi_c,
                                )
                            donor_col[nn] = c
                    for s in range(n_scalars):
                        val = xc[2 + s, e2] - (theta * donor_val[n_t, s] + (1.0 - theta) * donor_val[n_h, s])
                        Jdata[_find_slot(c, transport_row0 + s * E + e2, indptr, indices)] = val.imag / H

            # restore: drop the seed and put back the unseeded state taken above.  The
            # equilibrium warm start ``nj_cache[e]`` is left at its perturbed value on
            # purpose -- it only hints the next solve, and the perturbation is infinitesimal.
            xc[v, e] = x[v, e]
            est[:, e] = est_base


# --------------------------------------------------------------------------
# Python wrappers
# --------------------------------------------------------------------------


# See :func:`nefes._backend.jit_kernels`.  The wrappers below are absent: they read the
# compiled problem and allocate, which is not kernel work.
jit_kernels(__name__, ("assemble_residual", "_find_slot", "jacobian_fill"))

# The wrapper below is ordinary Python, so it reaches the generic kernel through a
# module-level name: a generic call made from an untyped caller has no argument type to take
# its form from, and binding the name after the decoration above is what makes it the
# compiled form rather than the body.
_ASSEMBLE_RESIDUAL = assemble_residual


def _resolve_node_eps(prob):
    """Per-element eps overrides as a dense float64[N] (< 0 -> follow global eps)."""
    if prob.node_eps is not None:
        return prob.node_eps
    return np.full(prob.n_nodes, -1.0, dtype=np.float64)


def _marker_row(prob):
    """Band-1 row of the transported burnt marker (``-1`` when the network carries none)."""
    return int(getattr(prob, "marker_row", -1))


def _marker_s(prob):
    """Advected-scalar index of the burnt marker (``-1`` when absent); band-1 row is ``2 + s``."""
    mr = int(getattr(prob, "marker_row", -1))
    return mr - 2 if mr >= 0 else -1


def _warm_cache(prob):
    """Fresh per-edge reacting warm-start cache and working space for one assembly pass.

    Each row opens ``Np + 3`` wide.
    ``Np`` product moles and the temperature seed the equilibrium composition.
    The two slots after them seed the outer kinetic-energy density root, one per leg: ``Np + 1``
    for the equilibrium leg and ``Np + 2`` for the frozen one, since a marker-gated edge solves
    both at its own density.
    That applies to reacting models only, and the perfect gas gets a row of ``KE_STATE_SLOTS``
    alone, which carries the recovered state.

    After those comes the equilibrium engine's working space, one edge's worth per row.
    An equilibrium solve needs about a dozen working arrays and converges in microseconds, so
    obtaining them costs more than the arithmetic once a network is solved thousands of times.
    It costs several times more again where the kernels are compiled ahead of time and an array
    comes back through numpy rather than from numba's allocator.
    Owning the space here makes that cost one allocation per assembly pass instead.

    Both assembly passes reuse within themselves.
    The Jacobian re-solves each edge's closure once per (variable, edge) complex-step column, and
    seeds it from the freshly-recovered base state.
    Recovering each edge once, the residual pass still evaluates the closure repeatedly inside the
    kinetic-energy root, and each of those evaluations seeds from the last.
    The array is allocated fresh per call either way, so no state carries over between iterates to
    risk diverging the cold first solve.
    """
    if prob.model_id == PERFECT_GAS or np.size(prob.ti) <= 7:
        # No chemistry to warm-start, but a row still carries the recovered state,
        # which every model writes through rather than returning.
        return np.zeros((prob.n_edges, KE_STATE_SLOTS), dtype=np.float64)
    Np = int(prob.ti[6])
    width = Np + 3 + int(equil_scratch_len(Np, int(prob.ti[0]), int(prob.ti[7]))) + KE_STATE_SLOTS
    return np.zeros((prob.n_edges, width), dtype=np.float64)


def residual(prob, x2d, eps, eps_fb, kappa=0.0, est_out=None):
    """Assemble the residual vector (R) for state ``x2d`` of shape (n_solve, E).

    ``est_out``, when given, is the ``(NS_EST, n_edges)`` array the recovered edge state is written
    into.  The pass builds that table in any case, so a caller that needs the recovered state
    alongside the residual gets it without a second recovery.  The pass overwrites the buffer
    rather than adding to it, and its dtype must be the state's: a real buffer on the complex path
    would drop the derivative seed the complex step carries, and silently.
    """
    R = np.zeros(prob.n_eq, dtype=x2d.dtype)
    if est_out is None:
        est = np.zeros((NS_EST, prob.n_edges), dtype=x2d.dtype)
    else:
        if est_out.dtype != x2d.dtype or est_out.shape != (NS_EST, prob.n_edges):
            raise ValueError(
                f"est_out must be a {(NS_EST, prob.n_edges)} array of dtype {x2d.dtype}; "
                f"got {est_out.shape} of {est_out.dtype}"
            )
        est = est_out
    _ASSEMBLE_RESIDUAL(
        prob.edge_model,
        prob.tf,
        prob.ti,
        prob.n_elem,
        np.ascontiguousarray(x2d),
        prob.area,
        prob.row_ptr,
        prob.col_edge,
        prob.orient,
        prob.tail_node,
        prob.head_node,
        prob.node_rid,
        prob.npar_f,
        prob.npar_fptr,
        prob.node_row_ptr,
        prob.transport_row0,
        _marker_row(prob),
        _marker_s(prob),
        eps,
        _resolve_node_eps(prob),
        eps_fb,
        kappa,
        est,
        R,
        _warm_cache(prob),
    )
    return R


def jacobian(prob, x2d, eps, eps_fb, kappa=0.0):
    """Assemble the sparse Jacobian (scipy CSC) for state ``x2d``."""
    Jdata = np.zeros(len(prob.indices), dtype=np.float64)
    jacobian_fill(
        prob.edge_model,
        prob.tf,
        prob.ti,
        prob.n_elem,
        np.ascontiguousarray(x2d),
        prob.area,
        prob.row_ptr,
        prob.col_edge,
        prob.orient,
        prob.tail_node,
        prob.head_node,
        prob.node_rid,
        prob.npar_f,
        prob.npar_fptr,
        prob.node_row_ptr,
        prob.transport_row0,
        _marker_row(prob),
        _marker_s(prob),
        prob.n_eq,
        prob.indptr,
        prob.indices,
        eps,
        _resolve_node_eps(prob),
        eps_fb,
        kappa,
        Jdata,
        _warm_cache(prob),
    )
    return sp.csc_matrix((Jdata, prob.indices, prob.indptr), shape=(prob.n_eq, prob.n_col))


def jacobian_dense(prob, x2d, eps, eps_fb, kappa=0.0, h=CS_H):
    """Reference dense complex-step Jacobian (full re-eval per column)."""
    n, E = prob.n_solve, prob.n_edges
    J = np.zeros((prob.n_eq, n * E))
    xc = x2d.astype(np.complex128)
    for e in range(E):
        for v in range(n):
            xc[v, e] = x2d[v, e] + 1j * h
            R = residual(prob, xc, eps, eps_fb, kappa)
            J[:, n * e + v] = R.imag / h
            xc[v, e] = x2d[v, e]
    return J
