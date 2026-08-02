"""Analytic acoustic stamps written onto ``A(omega)`` after ``J_alg + i*omega*M``.

The omega-dependent blocks and terminal closures:

* ``stamp_propagation`` -- the **duct** phase relations ``P(omega)``, the only bulk
  omega-dependent block.  For each duct it replaces three rows (its two node rows +
  the head edge's transport row) with the characteristic phase relations, built
  diagonally in the wave amplitudes ``w = (f, g, h)`` and mapped to solution-variable
  rows through ``L_e``.
* ``stamp_sources`` -- the dynamic-source ``S(omega)`` block: a flame's unsteady heat
  release on the downstream energy row, or a mass source's fluctuating injection on its
  node rows, each driven by a frequency-domain transfer function of a reference-edge
  fluctuation (:func:`build_source_stamps`).
* ``stamp_transfer_matrix`` -- a prescribed-response 2-port's ``w_down = TM(omega) w_up`` relation,
  overwriting the element's acoustic rows (:func:`build_tm_stamps`).
* ``stamp_boundaries`` -- the terminal reflection closures ``R(omega)`` of each explicit
  :class:`~nefes.perturbation.operator.boundary_bc.PerturbationBC`.
* ``stamp_isentropic`` -- pin the entropy characteristic to zero on every edge, reducing
  the operator to the two acoustic waves.

``build_storage`` assembles the storage ``M`` block -- the ``d/dt integral_V U``
term dropped at steady state.  It is populated per element through a small
registry (``_STORAGE_BUILDERS``, keyed by residual id).  A finite-volume
:func:`~nefes.elements.catalog.cavity` contributes its mass-row compliance, the
inline pressure elements their per-port compliance + series inertance, and the
manifolds their chamber compliance + per-branch neck inertance.  All of these
come from length/volume inputs read off the same per-port layer.  ``M`` enters the
operator as ``i*omega*M``, and its stored energy enters the acoustic-power
ledger (:func:`nefes.perturbation.fields.power._lumped_storage_energy`).

These run **above the @njit line** -- plain Python / SciPy.
"""

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from ...assembly.recover import ES_AREA, ES_C, ES_HT, ES_MDOT, ES_P, ES_RHO, ES_U
from ...chem.chemistry import node_heat_release
from ...elements.ids import (
    CAVITY,
    FLAME_HEAT_RELEASE,
    ISEN_AREA_CHANGE,
    JUNCTION,
    LINEAR_RESISTANCE,
    LOSS,
    SUDDEN_AREA_CHANGE,
)
from ...solver.report import states_table
from .characteristics import caloric_row, dq_to_dx, dx_to_char
from .matrices import partition
from .terminals import find_terminals
from .verify import duct_nodes, verify_acoustic


@dataclass
class DuctStamp:
    """Frozen per-duct data for the ``P(omega)`` stamp (built once per sweep)."""

    e0: int  # tail-station edge (port 0, points into the duct)
    e1: int  # head-station edge (port 1, points out of the duct)
    L0: np.ndarray  # 3x3 dx_to_char at e0's mean state
    L1: np.ndarray  # 3x3 dx_to_char at e1's mean state
    tau_p: float  # L / (u + c)
    tau_m: float  # L / (c - u)
    tau_0: float  # L / u   (inf when quiescent)
    u: float  # mean axial velocity (>= 0 along the duct axis)
    row_f: int  # duct node row holding the downstream (f) phase relation
    row_g: int  # duct node row holding the upstream (g) phase relation
    row_h: int  # head edge's transport row, repurposed for the entropy (h) phase
    cols0: tuple  # the 3 columns of e0
    cols1: tuple  # the 3 columns of e1
    # transported composition scalars (s >= 1) convect at u like the entropy wave; each gets
    # the same downstream-edge transport row carrying xi(head) = P0 xi(tail).  Empty for an
    # inert (single-scalar, h_t-only) gas.  comp_cols0/1 are the scalar's tail/head columns.
    comp_rows: tuple = ()
    comp_cols0: tuple = ()
    comp_cols1: tuple = ()


def build_duct_stamps(prob, x_bar, u_floor=1e-8):
    """Build the per-duct ``P(omega)`` data at the frozen mean state ``x_bar``.

    Runs ``verify_acoustic`` first (pinned orientation, subsonic, length > 0).  Each edge's
    caloric coupling is read from the edge-state table (:func:`characteristics.caloric_row`),
    so the characteristic maps are consistent with the mean-flow Jacobian for every gas model.
    """
    verify_acoustic(prob, x_bar)
    return build_duct_stamps_from_est(prob, states_table(prob, x_bar, caloric=True, acoustic=True), u_floor)


def build_duct_stamps_from_est(prob, est, u_floor=1e-8):
    """Per-duct ``P(omega)`` data from a precomputed mean edge-state table ``est``.

    The frozen-mean half of :func:`build_duct_stamps`, which calls this after recovering
    ``est`` and verifying the network.  Separated so one table serves every builder a sweep
    needs, rather than each recovering its own; the table is read, never written.
    """
    ns = int(prob.n_solve)
    stamps = []
    for n in duct_nodes(prob):
        base = int(prob.row_ptr[n])
        e0 = int(prob.col_edge[base])
        e1 = int(prob.col_edge[base + 1])
        length = float(prob.npar_f[int(prob.npar_fptr[n])])

        # the duct is constant-area and lossless: e0 and e1 share the mean state.
        rho = float(est[ES_RHO, e0])
        c = float(est[ES_C, e0])
        u = float(est[ES_U, e0])
        L0 = dx_to_char(rho, c, u, float(est[ES_AREA, e0]), caloric_row(est[:, e0]))
        L1 = dx_to_char(
            float(est[ES_RHO, e1]),
            float(est[ES_C, e1]),
            float(est[ES_U, e1]),
            float(est[ES_AREA, e1]),
            caloric_row(est[:, e1]),
        )

        tau_p = length / (u + c)
        tau_m = length / (c - u)
        tau_0 = length / u if abs(u) > u_floor else np.inf

        # composition scalars (transport index s = 1 .. n_scalars-1; solve var 2+s) ride the
        # convected wave at u, just like the entropy/h_t scalar (s=0); their phase row belongs on
        # the same downstream edge.  n_scalars = n_solve - 2 (s=0 is h_t).
        tr0 = int(prob.transport_row0)
        E = int(prob.n_edges)
        e_down = e0 if u < -u_floor else e1
        n_scalars = ns - 2
        comp_rows = tuple(tr0 + s * E + e_down for s in range(1, n_scalars))
        comp_cols0 = tuple(ns * e0 + (2 + s) for s in range(1, n_scalars))
        comp_cols1 = tuple(ns * e1 + (2 + s) for s in range(1, n_scalars))

        r0 = int(prob.node_row_ptr[n])
        stamps.append(
            DuctStamp(
                e0=e0,
                e1=e1,
                L0=L0,
                L1=L1,
                tau_p=tau_p,
                tau_m=tau_m,
                tau_0=tau_0,
                u=u,
                row_f=r0,
                row_g=r0 + 1,
                # entropy phase relation belongs on the *downstream* edge's transport row
                # (head for forward/quiescent flow, tail under backflow), leaving the
                # genuine-inflow edge's transport row free for the boundary entropy seat.
                row_h=tr0 + (e0 if u < -u_floor else e1),
                cols0=tuple(ns * e0 + v for v in range(3)),
                cols1=tuple(ns * e1 + v for v in range(3)),
                comp_rows=comp_rows,
                comp_cols0=comp_cols0,
                comp_cols1=comp_cols1,
            )
        )
    return stamps


def _set_row(A, row, cols0, coeff0, cols1, coeff1):
    """Overwrite a full LIL row with two length-3 coefficient blocks."""
    A.rows[row] = []
    A.data[row] = []
    for c, v in zip(cols0, coeff0):
        A[row, c] = v
    for c, v in zip(cols1, coeff1):
        A[row, c] = v


def stamp_propagation(A, omega, duct_stamps, u_floor=1e-8, skip_entropy=False, skip_composition=None):
    """Apply the duct phase relations ``P(omega)`` to LIL matrix ``A`` in place.

    For each duct (tail station ``0`` -> head station ``1``):
        f1 = Pp*f0,   g0 = Pm*g1,   h1 = P0*h0,
    with ``Pp = exp(-i w tau_+)``, ``Pm = exp(-i w tau_-)``, ``P0 = exp(-i w
    tau_0)``.  At a quiescent duct (u ~ 0) the entropy wave is stationary and
    decoupled, so ``P0 = 1``.

    ``skip_entropy`` (set when the entropy wave is pinned) omits the entropy (h) phase row
    entirely: it would only be overwritten by :func:`stamp_isentropic` with ``h = 0``,
    and at a complex ``omega`` its ``exp(-i w tau_0)`` can overflow needlessly.
    ``skip_composition`` does the same for the composition scalar rows (their transport
    keeps the steady, delay-free relation of the mean Jacobian); it defaults to
    ``skip_entropy`` so the historical single-switch behavior is preserved.
    """
    if skip_composition is None:
        skip_composition = skip_entropy
    for st in duct_stamps:
        Pp = np.exp(-1j * omega * st.tau_p)
        Pm = np.exp(-1j * omega * st.tau_m)

        # Row f:  f1 - Pp*f0 = 0
        _set_row(A, st.row_f, st.cols0, -Pp * st.L0[0, :], st.cols1, st.L1[0, :])
        # Row g:  g0 - Pm*g1 = 0
        _set_row(A, st.row_g, st.cols0, st.L0[1, :], st.cols1, -Pm * st.L1[1, :])
        if skip_entropy and skip_composition:
            continue
        P0 = np.exp(-1j * omega * st.tau_0) if abs(st.u) > u_floor else 1.0 + 0.0j
        if not skip_entropy:
            # Row h:  h1 - P0*h0 = 0.  Skipped when the entropy wave is pinned: the row would
            # only be overwritten by stamp_isentropic, and exp(-i w tau_0) can overflow at
            # complex omega.
            _set_row(A, st.row_h, st.cols0, -P0 * st.L0[2, :], st.cols1, st.L1[2, :])
        if not skip_composition:
            # Composition scalars convect at u too (xi(head) = P0 xi(tail)); when frozen their
            # rows keep the steady, delay-free J_alg convection instead.
            for row, c0, c1 in zip(st.comp_rows, st.comp_cols0, st.comp_cols1):
                _set_row(A, row, (c0,), (-P0,), (c1,), (1.0 + 0.0j,))


@dataclass
class SourceTerm:
    """One precomputed transfer-function term of a dynamic source ``S(omega)``.

    The term contributes ``factor * F(omega) * (coeff . x_ref)`` to a residual row,
    where ``coeff`` already folds the per-term ``gain`` and the ``1/phi_bar``
    normalization, and ``cols`` are its columns in the operator (the reference edge's
    solve variables).
    """

    transfer: object  # nefes.elements.dynamic_source.TransferFunction
    cols: np.ndarray  # int[k]   columns ns*ref_edge + v of the nonzero coefficients
    coeff: np.ndarray  # complex[k]  gain * functional / phi_bar at the reference edge


@dataclass
class SourceStamp:
    """Precomputed ``S(omega)`` stamp for one dynamic-source element.

    Each frequency adds ``rows[r] += factors[r] * sum_k term_k`` -- the source
    *adds* to the rows ``J_alg`` already populates (it never overwrites them), so the
    feedback rides on top of the converged jump conditions.
    """

    rows: tuple  # residual rows the response feeds
    factors: np.ndarray  # real factor per row (e.g. -Q_bar/mdot for heat release)
    terms: list  # list of SourceTerm (summed)
    edges: tuple  # downstream edges to keep physical under isentropic (heat release)
    node: int  # the source element (for diagnostics)
    analytic: bool  # whether every transfer function is complex-analytic (stability)
    max_delay: float  # longest pure delay [s] across the terms (contour overflow clamp)


def _ref_functional(quantity, est_col, x_bar_col, scalar_names):
    """Linear functional + mean of a reference quantity at one edge.

    Returns ``(idx, vec, mean)``: the solve-variable indices ``idx`` (within the edge
    block) carrying the nonzero coefficients ``vec`` of ``phi' = vec . x_edge``, and the
    mean value ``phi_bar`` used to normalize the fractional response.  A velocity/density
    reference is extracted from ``(mdot', p', h_t')`` with the edge's own caloric coupling
    (:func:`characteristics.caloric_row`, from the state table), correct for every gas model.
    """
    rho = float(est_col[ES_RHO])
    u = float(est_col[ES_U])
    p = float(est_col[ES_P])
    area = float(est_col[ES_AREA])
    mdot = float(est_col[ES_MDOT])
    if quantity == "mdot":
        return np.array([0]), np.array([1.0]), mdot
    if quantity == "p":
        return np.array([1]), np.array([1.0]), p
    if quantity in ("u", "rho"):
        # primitives (drho, du, dp) = inv(dq_to_dx) . (dmdot, dp, dht)
        inv = np.linalg.inv(dq_to_dx(rho, u, area, caloric_row(est_col)))
        row = 1 if quantity == "u" else 0
        mean = u if quantity == "u" else rho
        return np.array([0, 1, 2]), inv[row, :].astype(float), mean
    if quantity.startswith("Z:"):
        name = quantity[2:]
        if name not in scalar_names:
            raise ValueError(
                f"reference quantity {quantity!r} names an unknown composition scalar; "
                f"available: {list(scalar_names)}"
            )
        s = list(scalar_names).index(name)
        return np.array([3 + s]), np.array([1.0]), float(x_bar_col[3 + s])
    raise ValueError(f"unsupported reference quantity {quantity!r}")


def build_source_stamps(prob, x_bar, u_floor=1e-8):
    """Precompute the ``S(omega)`` stamps for every dynamic-source element.

    Reads ``prob.node_dynamic_source`` (the :class:`~nefes.elements.dynamic_source.DynamicSource`
    descriptors) and resolves, at the frozen mean state, each element's target rows,
    the constant de-normalization factor, and per-term reference functionals.  Returns
    ``(stamps, flame_edges)`` where ``flame_edges`` are the downstream edges whose
    energy row must stay physical under the isentropic assembly (the active flame still
    adds heat even when convected entropy is dropped elsewhere).
    """
    srcs = getattr(prob, "node_dynamic_source", ()) or ()
    if not any(s is not None for s in srcs):
        return [], frozenset()
    return build_source_stamps_from_est(prob, x_bar, states_table(prob, x_bar, caloric=True, acoustic=True), u_floor)


def build_source_stamps_from_est(prob, x_bar, est, u_floor=1e-8):
    """The ``S(omega)`` stamps from a precomputed mean edge-state table ``est``.

    The frozen-mean half of :func:`build_source_stamps`, which calls this after recovering
    ``est``.  ``x_bar`` is still wanted here: a reference functional reads the solve state
    directly, not only the recovered one.
    """
    srcs = getattr(prob, "node_dynamic_source", ()) or ()
    if not any(s is not None for s in srcs):
        return [], frozenset()

    x_bar = np.ascontiguousarray(x_bar)
    ns = int(prob.n_solve)
    tr0 = int(prob.transport_row0)
    scalar_names = tuple(getattr(prob, "scalar_names", ()) or ())

    def make_terms(desc):
        terms = []
        for t in desc.terms:
            e = int(t.ref_edge)
            idx, vec, mean = _ref_functional(t.quantity, est[:, e], x_bar[:, e], scalar_names)
            # guard only against a literal divide-by-zero; a small-but-finite mean (low
            # Mach) gives a large -- and physically correct -- fractional response 1/phi_bar.
            if abs(mean) <= 1e-30:
                raise ValueError(
                    f"dynamic source at node references {t.quantity!r} on edge {e}, whose mean "
                    f"value is ~ 0; the fractional response phi'/phi_bar is undefined there "
                    "(reference a flowing edge or a different quantity)"
                )
            coeff = (float(t.gain) / mean) * vec.astype(np.complex128)
            cols = np.array([ns * e + int(v) for v in idx], dtype=np.intp)
            terms.append(SourceTerm(transfer=t.transfer, cols=cols, coeff=coeff))
        return terms

    stamps = []
    flame_edges = set()
    for n in range(int(prob.n_nodes)):
        desc = srcs[n]
        if desc is None:
            continue
        base = int(prob.row_ptr[n])
        deg = int(prob.row_ptr[n + 1]) - base
        r0 = int(prob.node_row_ptr[n])
        pb = int(prob.npar_fptr[n])
        terms = make_terms(desc)

        if desc.target == "Qdot":
            if deg != 2:
                raise ValueError(f"heat-release dynamic source at node {n} must be a 2-port flame")
            # downstream (outflow) edge: the port whose oriented mdot leaves the node
            ports = [(int(prob.col_edge[base + i]), int(prob.orient[base + i])) for i in range(2)]
            outs = [(e, s) for (e, s) in ports if s * float(est[ES_MDOT, e]) > 0.0]
            ins = [(e, s) for (e, s) in ports if s * float(est[ES_MDOT, e]) <= 0.0]
            if len(outs) != 1 or len(ins) != 1:
                raise ValueError(
                    f"heat-release dynamic source at node {n} needs a single through-flow "
                    "direction (one inflow, one outflow edge) at the mean state"
                )
            e_out, s_out = outs[0]
            mdot_mag = s_out * float(est[ES_MDOT, e_out])  # > 0
            q_mean = _mean_heat_release(prob, x_bar, n, pb, est, desc.q_mean)
            delta = q_mean / mdot_mag  # specific enthalpy rise [J/kg]
            rows = (tr0 + e_out,)  # downstream total-enthalpy (energy) transport row
            factors = np.array([-delta], dtype=float)  # residual: h_t - H_donor - q'/mdot
            edges = (e_out,)
            flame_edges.add(e_out)
        else:  # target == "mdot": injected mass-flow modulation (a fluctuating injector)
            if deg != 2:
                raise ValueError(f"mass-flow dynamic source at node {n} must be a 2-port inline injector")
            a0 = float(est[ES_AREA, int(prob.col_edge[base])])
            mdot_src = desc.q_mean if desc.q_mean is not None else float(prob.npar_f[pb + 0])
            u_inj = float(prob.npar_f[pb + 1]) if int(prob.npar_fptr[n + 1]) - pb > 1 else 0.0
            # outflow port (oriented mdot leaving the node): the injected stream mixes into it
            ports = [(int(prob.col_edge[base + i]), int(prob.orient[base + i])) for i in range(2)]
            outs = [(e, s) for (e, s) in ports if s * float(est[ES_MDOT, e]) > 0.0]
            if len(outs) != 1:
                raise ValueError(
                    f"mass-flow dynamic source at node {n} needs a single through-flow direction "
                    "(one inflow, one outflow edge) at the mean state"
                )
            e_out, s_out = outs[0]
            mdot_out = s_out * float(est[ES_MDOT, e_out])  # > 0 (= inflow + injected, the mix weight)
            # mass row r0: residual ... - mdot_src';  momentum row r0+1: ... - mdot_src' u_inj / a0.
            rows = [r0, r0 + 1]
            factors = [-mdot_src, -mdot_src * u_inj / a0]
            # conserved-scalar mixing: a fuel pulse mdot_src' moves every advected scalar at the
            # outflow toward the injected stream.  The outflow mix is phi_out = (sum w_i phi_i +
            # mdot_src phi_src) / mdot_out, so d(mix)/d(mdot_src) = (phi_src - phi_out)/mdot_out and
            # the transport residual (phi_out - mix) gains  -mdot_src (phi_src - phi_out)/mdot_out.
            # s = 0 is the injected total enthalpy h_t,src (an enthalpy/entropy spot); s >= 1 are the
            # injected composition scalars (the equivalence-ratio wave the downstream flame burns).
            n_scalars = ns - 2
            E = int(prob.n_edges)
            for s in range(n_scalars):
                phi_src = float(prob.npar_f[pb + 2 + s])
                phi_out = float(x_bar[2 + s, e_out])
                rows.append(tr0 + s * E + e_out)
                factors.append(-mdot_src * (phi_src - phi_out) / mdot_out)
            rows = tuple(rows)
            factors = np.array(factors, dtype=float)
            # the injected enthalpy modulates the outflow entropy row; keep it physical under the
            # isentropic assembly (an active source edge, like a flame's heat-release row).
            edges = (e_out,)
            flame_edges.add(e_out)

        stamps.append(
            SourceStamp(
                rows=rows,
                factors=factors,
                terms=terms,
                edges=edges,
                node=n,
                analytic=desc.analytic,
                max_delay=desc.max_delay,
            )
        )
    return stamps, frozenset(flame_edges)


def _mean_heat_release(prob, x_bar, n, pb, est, q_mean):
    """Mean heat release ``Q_bar`` [W] for the FTF de-normalization.

    An explicit ``q_mean`` takes precedence.
    Otherwise it is derived from the converged mean flame: the perfect-gas heat-release flame
    carries its power as a parameter, whereas any other element uses the sensible
    total-enthalpy rise of its through-flow (:func:`~nefes.chem.chemistry.node_heat_release`).
    For the reacting equilibrium flame that rise is exact, being the formation-enthalpy drop
    from frozen reactants to equilibrium products, with no specific-heat approximation.
    """
    if q_mean is not None:
        return float(q_mean)
    if int(prob.node_rid[n]) == FLAME_HEAT_RELEASE:
        return float(prob.npar_f[pb + 0])  # Qdot [W], the kernel's own source
    return float(node_heat_release(prob, x_bar, n, est=est))


def stamp_sources(A, omega, source_stamps):
    """Apply the dynamic-source block ``S(omega)`` to LIL matrix ``A`` in place.

    For each precomputed :class:`SourceStamp` and each of its rows ``r`` (factor
    ``fr``), adds ``fr * sum_k F_k(omega) * coeff_k`` into the reference columns --
    *accumulating* onto the rows ``J_alg`` already wrote (the steady jump linearized),
    so the feedback rides on top of them.  ``omega`` is angular (rad/s); transfer
    functions are evaluated at ``f = omega / 2 pi`` (Hz, project convention).
    """
    if not source_stamps:
        return
    freq = omega / (2.0 * np.pi)
    for st in source_stamps:
        # per-term scalar response F_k(f); broadcast scalar input -> scalar output
        scalars = [complex(np.asarray(term.transfer(freq)).reshape(-1)[0]) for term in st.terms]
        for r, fr in zip(st.rows, st.factors):
            for term, Fk in zip(st.terms, scalars):
                contrib = (fr * Fk) * term.coeff
                for c, v in zip(term.cols, contrib):
                    A[r, int(c)] = A[r, int(c)] + v


@dataclass
class TMStamp:
    """Precomputed transfer-matrix stamp for one ``TRANSFER_MATRIX`` element.

    The element's acoustic rows are **overwritten** (like a duct's phase relations) with
    ``w_down = TM(omega) . w_up`` -- the user 2-port response replacing the linearized
    area-change jump.  ``w = (f, g, h)`` are the characteristic amplitudes read along each
    edge's own orientation: port ``e_up`` (the first incident edge) is the input, ``e_down`` the
    output.  Row ``i`` of the relation lands on ``rows[i]``; the ``h`` (entropy) relation of
    a 3x3 matrix lies on the flow-downstream edge's transport row, exactly like the duct.
    """

    rows: tuple  # residual rows overwritten: (node row 0, node row 1[, downstream transport])
    e_up: int  # orientation port 0 -- the transfer-matrix input edge
    e_down: int  # orientation port 1 -- the transfer-matrix output edge
    up_cols: tuple  # the 3 acoustic columns of e_up
    down_cols: tuple  # the 3 acoustic columns of e_down
    L_up: np.ndarray  # 3x3 dx_to_char at e_up (w_up = L_up . dx_up)
    L_down: np.ndarray  # 3x3 dx_to_char at e_down
    transfer: object  # nefes.perturbation.matrix.TransferMatrix (evaluated at f = omega/2pi)
    N: int  # matrix dimension: 2 (acoustic) or 3 (with entropy)
    node: int  # the element (for diagnostics)
    analytic: bool  # whether TM(omega) continues to complex frequency (stability)
    max_delay: float  # longest pure delay [s] carried by the continuation (contour clamp)


def build_tm_stamps(prob, x_bar, u_floor=1e-8):
    """Precompute the transfer-matrix stamps for every ``TRANSFER_MATRIX`` element.

    Reads ``prob.node_transfer_matrix`` (the
    :class:`~nefes.perturbation.matrix.TransferMatrix` descriptors) and resolves, at the
    frozen mean state, each element's overwritten rows, the two faces' characteristic maps
    ``L_e`` and the orientation port ordering.  Returns the list of :class:`TMStamp`.
    """
    tms = getattr(prob, "node_transfer_matrix", ()) or ()
    if not any(t is not None for t in tms):
        return []
    return build_tm_stamps_from_est(prob, states_table(prob, x_bar, caloric=True, acoustic=True), u_floor)


def build_tm_stamps_from_est(prob, est, u_floor=1e-8):
    """The transfer-matrix stamps from a precomputed mean edge-state table ``est``.

    The frozen-mean half of :func:`build_tm_stamps`, which calls this after recovering ``est``.
    """
    tms = getattr(prob, "node_transfer_matrix", ()) or ()
    if not any(t is not None for t in tms):
        return []
    ns = int(prob.n_solve)
    tr0 = int(prob.transport_row0)
    stamps = []
    for n in range(int(prob.n_nodes)):
        tm = tms[n]
        if tm is None or getattr(tm, "is_unknown", False):
            # an unknown-marker element stays acoustically an isentropic area change (its J_alg
            # rows) until identification resolves the matrix; nothing to stamp.
            continue
        base = int(prob.row_ptr[n])
        deg = int(prob.row_ptr[n + 1]) - base
        if deg != 2:
            raise ValueError(f"a transfer-matrix element at node {n} must be a 2-port; got degree {deg}")
        N = int(getattr(tm, "n", 0))
        if N not in (2, 3):
            raise ValueError(
                f"element transfer matrix at node {n} must be 2x2 (acoustic) or 3x3 (with entropy); got N={N}"
            )
        e0 = int(prob.col_edge[base])
        s0 = int(prob.orient[base])
        e1 = int(prob.col_edge[base + 1])
        s1 = int(prob.orient[base + 1])
        r0 = int(prob.node_row_ptr[n])

        def _L(e):
            return dx_to_char(
                float(est[ES_RHO, e]),
                float(est[ES_C, e]),
                float(est[ES_U, e]),
                float(est[ES_AREA, e]),
                caloric_row(est[:, e]),
            )

        # flow-downstream edge (oriented mdot leaving the node): where the h-relation sits,
        # matching the duct convention (leaves the inflow edge's transport row free).
        mdot1 = s1 * float(est[ES_MDOT, e1])
        mdot0 = s0 * float(est[ES_MDOT, e0])
        e_down_flow = e1 if mdot1 > 0.0 else (e0 if mdot0 > 0.0 else e1)

        rows = (r0, r0 + 1, tr0 + e_down_flow) if N == 3 else (r0, r0 + 1)
        stamps.append(
            TMStamp(
                rows=rows,
                e_up=e0,
                e_down=e1,
                up_cols=tuple(ns * e0 + v for v in range(3)),
                down_cols=tuple(ns * e1 + v for v in range(3)),
                L_up=_L(e0),
                L_down=_L(e1),
                transfer=tm,
                N=N,
                node=n,
                analytic=bool(getattr(tm, "analytic", False)),
                max_delay=float(getattr(tm, "max_delay", 0.0)),
            )
        )
    return stamps


def _tm_block(transfer, L_up, N, freq):
    """The upstream coefficient block ``-(TM(freq) . L_up[:N])`` (shape ``N x 3``)."""
    T = np.asarray(transfer(freq), dtype=np.complex128)
    T = T.reshape(N, N) if T.size == N * N else T[0]
    return -(T @ L_up[:N, :])


def stamp_transfer_matrix(A, omega, tm_stamps, u_floor=1e-8, skip_entropy=False):
    """Apply the transfer-matrix relations to LIL matrix ``A`` in place (overwrite).

    For each element, evaluates ``TM(omega/2pi)`` and overwrites its rows with
    ``L_down . dx_down - TM . L_up . dx_up = 0`` (one row per characteristic).  Under
    ``skip_entropy`` (isentropic assembly) the entropy (``h``, row 2) relation is omitted --
    :func:`stamp_isentropic` pins that row to ``h = 0`` instead, so the element is treated as
    a 2-wave acoustic 2-port regardless of the matrix dimension.
    """
    if not tm_stamps:
        return
    freq = omega / (2.0 * np.pi)  # transfer matrices are in Hz (project convention)
    for st in tm_stamps:
        n_written = 2 if skip_entropy else st.N
        block_up = _tm_block(st.transfer, st.L_up, st.N, freq)  # (N, 3)
        for i in range(n_written):
            _set_row(A, st.rows[i], st.up_cols, block_up[i, :], st.down_cols, st.L_down[i, :].astype(np.complex128))


def _terminal_scalar_seats(prob, t, bc, e, specify, freq, x_bar):
    """Driven composition waves seated at a genuine-inflow terminal: ``(row, cols, coeff, rhs)``.

    A transported composition scalar convects at the mean speed ``u`` like the entropy wave, so it
    is to be specified exactly where the entropy wave is, at a genuine inflow.
    Where the transported scalars partition unity, as feed-stream mixture fractions with
    ``sum_k xbar_k = 1``, driving a stream ``f`` seats the physical **equivalence-ratio
    direction**.
    ``xi'_f`` rises and the other streams present in the feed fall in proportion, with
    ``d_f = 1`` and ``d_k = -xbar_k / (1 - xbar_f)`` for ``k != f``, so ``sum_k xi'_k = 0``.
    The wave therefore trades one stream for another at constant total mass, and is silent,
    carrying no ``mdot'`` and no ``p'``.
    For free passive scalars, which do not partition unity, the seat is the lone scalar itself.
    Each involved scalar is seated as a diagonal identity on its own transport row.
    The seated wave still radiates sound downstream wherever the linearization is inherited,
    since the full Jacobian carries composition into acoustics at a flame, an area change, or an
    inherited compact nozzle.
    Raises where the convected waves are outgoing, where a named scalar is not transported, and,
    for stream fractions, where the driven stream is essentially the feed's only stream, since
    raising it alone would be the non-physical mass-loading mode.
    """
    families = [f for f in bc.driven if f not in ("acoustic", "entropy")]
    if not families:
        return ()
    names = tuple(getattr(prob, "scalar_names", ()) or ())
    if 2 not in specify:  # h (entropy/convected) index: the convected waves are arriving here
        raise ValueError(
            f"cannot drive composition wave(s) {families} at this terminal: the convected waves leave the "
            "domain here -- drive a composition wave only at a genuine inflow."
        )
    K = len(names)
    xbar = np.real(np.asarray(x_bar[3 : 3 + K, e])).astype(float) if K else np.zeros(0)
    # the sum-zero equivalence-ratio constraint is meaningful only where the scalars partition unity
    # (mass-conserving stream fractions); free passive scalars keep the lone-scalar seat.
    is_partition = K > 0 and abs(float(xbar.sum()) - 1.0) < 1e-6
    ns, E, tr0 = int(prob.n_solve), int(prob.n_edges), int(prob.transport_row0)

    direction = np.zeros(K, dtype=np.complex128)  # accumulated xi' seat over all driven scalars
    involved = np.zeros(K, dtype=bool)  # scalars a drive touches, independent of its amplitude
    for fam in families:
        if fam not in names:
            raise ValueError(f"unknown composition wave family {fam!r}; the network transports {list(names)}.")
        f = names.index(fam)  # 0-based over the transported scalars
        d = np.zeros(K)
        d[f] = 1.0
        if is_partition:
            x_f = xbar[f]
            if 1.0 - x_f < 1e-6:
                raise ValueError(
                    f"cannot drive composition wave {fam!r} at this feed: {fam!r} is essentially the only stream "
                    f"present (mean fraction {x_f:.4g}), so raising it alone is the (non-physical) mass-loading "
                    "mode. Feed a blend of at least two streams so the wave can trade one stream for another at "
                    "constant mass."
                )
            # raise fam, lower the other present streams in proportion (relative blend fixed),
            # so sum(xi') = 0: a constant-mass equivalence-ratio wave.
            for k in range(K):
                if k != f and xbar[k] > 0.0:
                    d[k] = -xbar[k] / (1.0 - x_f)
        amp = complex(bc._drive_amplitude(fam, freq))
        direction = direction + amp * d
        involved |= d != 0.0

    # Seat every scalar the drives touch, not only those with a nonzero amplitude at this
    # frequency: a frequency-dependent drive may pass through zero mid-sweep (or at the
    # pattern-probe frequency), and dropping the seat there would leave the transport row
    # empty -- an exactly singular operator -- rather than a zero-amplitude drive.
    seats = []
    for k in range(K):
        if involved[k]:
            row = tr0 + (k + 1) * E + e  # stream k's transport row on the terminal edge
            col = ns * e + 3 + k  # stream k's column (band-1 var 3 + k)
            seats.append((row, (col,), np.array([1.0 + 0.0j]), complex(direction[k])))
    return seats


def _terminal_closure(prob, est, t, bc, omega, x_bar):
    """Per to-specify wave at terminal ``t``: ``(row, cols, coeff_block, rhs)``.

    Builds the matrix closure ``w[specify] = A(omega) @ w[arriving] + b`` via
    :meth:`PerturbationBC.closure` over the mean-state wave partition
    (:func:`matrices.partition`), and maps each to-specify wave to its matrix row -- the acoustic
    wave on the boundary node row, the (inflow) entropy wave on the edge's transport row.  The
    length-3 coefficient block over the edge's acoustic columns is ``L_e[specify] - sum_j A[.,j]
    L_e[arriving_j]`` and ``rhs`` its forcing.  Any **driven reacting-scalar** waves are appended
    as diagonal seats on their transport rows (see :func:`_terminal_scalar_seats`).  The edge's
    caloric coupling is read from the state table (:func:`characteristics.caloric_row`).
    """
    e = t.edge
    rho, c, u = float(est[ES_RHO, e]), float(est[ES_C, e]), float(est[ES_U, e])
    p, area = float(est[ES_P, e]), float(est[ES_AREA, e])
    m_out = (u / c) if not t.at_tail else (-u / c)  # outward-normal mean Mach
    specify, arriving = partition(u, c, "a" if t.at_tail else "b")
    freq = omega / (2.0 * np.pi)  # BC carriers (tables/callables) are in Hz; operator stays in omega
    Amat, bvec = bc.closure(freq, rho, c, u, m_out, specify, arriving, p=p)
    L_e = dx_to_char(rho, c, u, area, caloric_row(est[:, e]))
    acou_cols = tuple(int(prob.n_solve) * e + v for v in range(3))
    out = []
    for i, ch in enumerate(specify):
        row = t.row if ch in (0, 1) else int(prob.transport_row0) + e  # acoustic -> node, entropy -> transport
        coeff = L_e[ch, :].astype(np.complex128)
        for j, cha in enumerate(arriving):
            coeff = coeff - Amat[i, j] * L_e[cha, :]
        out.append((row, acou_cols, coeff, complex(bvec[i])))
    out.extend(_terminal_scalar_seats(prob, t, bc, e, specify, freq, x_bar))
    return out


def stamp_boundaries(A, omega, prob, x_bar, est=None):
    """Stamp terminal reflection closures ``R(omega)`` onto LIL ``A``.

    Each single-port terminal carrying an explicit ``PerturbationBC`` (anything but
    ``inherit``) has the rows of its to-specify waves overwritten with the matrix
    closure ``w[specify] = A(omega) @ w[arriving] + b`` (``b`` built by
    :func:`boundary_forcing`).  The acoustic to-specify wave lands on the boundary node
    row; at an inflow (tail) terminal the incoming entropy wave is also seated, on that
    edge's transport row -- always a duct *tail* edge, so it never collides with the
    duct stamp's head-edge entropy phase.  Terminals left at
    ``inherit`` keep their linearized mean boundary row from ``J_alg``.  Each terminal edge's
    caloric coupling is read from the state table (:func:`characteristics.caloric_row`).
    """
    node_bc = prob.node_bc
    if not node_bc:
        return
    # This runs once per frequency of a sweep, so the table comes from the caller wherever
    # there is one to give -- recovering it here would put a full state recovery, and on a
    # reacting network its complex step, inside the frequency loop.
    if est is None:
        est = states_table(prob, x_bar, caloric=True, acoustic=True)
    for t in find_terminals(prob):
        bc = node_bc[t.node] if t.node < len(node_bc) else None
        if bc is None or not getattr(bc, "stamps_terminal", False):
            continue
        for row, cols, coeff, _rhs in _terminal_closure(prob, est, t, bc, omega, x_bar):
            _set_row(A, row, cols, coeff, (), ())


def stamp_isentropic(A, prob, est, skip_edges=()):
    """Pin the entropy characteristic to zero on every edge: ``rho' = p'/c^2`` (isentropic).

    The entropy characteristic is ``h = rho' - p'/c^2``, so enforcing
    ``h_e = L_e[2, :] @ dx_e = 0`` on each edge ``e`` removes the convected entropy wave
    from ``A(omega)`` entirely -- the standard isentropic acoustic assumption, where density
    perturbations follow pressure alone.  Each edge's transport (entropy) row is overwritten
    with this constraint, so the operator keeps its size and the *same* solver / contour
    layer applies unchanged.

    ``skip_edges`` are left physical rather than pinned: the energy rows downstream of heat
    addition, covering both an active flame's source row and the steady energy jump of a passive
    one (:func:`heat_addition_edges`).
    At a heat-adding element shedding a temperature spot, the entropy fluctuation scales as
    ``u'/u_bar``, so its convective flux survives the zero-Mach limit.
    Pinning that row would silently replace the zero-Mach velocity-continuity jump by a
    mass-flux-continuity jump, and detune every resonance the temperature discontinuity takes
    part in.
    Dropping convected entropy in the ducts while keeping the heat-addition energy jump is the
    standard acoustic network with a compact flame: the flame still adds heat, although the
    entropy spot it sheds is not convected.

    The constraint is ``omega``-independent (no phase), so applied after the duct and
    boundary stamps it cleanly overrides whatever they wrote on the entropy rows, and it is
    folded into the frozen base of the fast assembler (:class:`operator._AssemblyPlan`).
    """
    skip = set(int(e) for e in skip_edges)
    ns = int(prob.n_solve)
    tr0 = int(prob.transport_row0)
    for e in range(int(prob.n_edges)):
        if e in skip:
            continue
        L_e = dx_to_char(
            float(est[ES_RHO, e]),
            float(est[ES_C, e]),
            float(est[ES_U, e]),
            float(est[ES_AREA, e]),
            caloric_row(est[:, e]),
        )
        cols = tuple(ns * e + v for v in range(3))
        # transport row of edge e becomes  h_e = L_e[2, :] . dx_e = 0
        _set_row(A, tr0 + e, cols, L_e[2, :].astype(np.complex128), (), ())


def heat_addition_edges(prob, est, rel_tol=1e-3):
    """Downstream edges of elements that add heat to the through-flow.

    Scans every two-port element for a total-enthalpy jump between its inflow and outflow edge at
    the mean state.
    Every adiabatic element conserves the total enthalpy exactly, whether an area change, an
    orifice or a valve, and whether lossy or not, so a jump marks steady heat addition or
    removal.
    Such an element converts a mass-flow fluctuation into a temperature spot whose density
    contribution scales as ``u'/u_bar``, and that spot's convective flux survives the zero-Mach
    limit.
    The edge's energy row must therefore stay physical under the isentropic reduction (see
    :func:`stamp_isentropic`).
    Active flames are detected independently through their dynamic source, and this detects the
    passive ones, whose steady energy jump the entropy pin would otherwise overwrite.
    An equilibrium, reacting, flame conserves the total enthalpy and is not flagged here, since
    its temperature jump rides on the composition scalars, which the reduction already keeps.

    Parameters
    ----------
    prob : CompiledProblem
        The compiled network.
    est : ndarray
        Edge-state table from :func:`~nefes.assembly.recover.states_table`.
    rel_tol : float, optional
        Total-enthalpy-jump threshold, relative to the squared inflow sound speed (a
        specific-enthalpy scale that stays positive for every gas model); far above a
        converged solve's residual, far below any heating element's jump.

    Returns
    -------
    set of int
        Downstream (outflow) edge indices of the detected heat-adding elements.
    """
    edges = set()
    for n in range(int(prob.n_nodes)):
        base = int(prob.row_ptr[n])
        deg = int(prob.row_ptr[n + 1]) - base
        if deg != 2:
            continue
        ports = [(int(prob.col_edge[base + i]), int(prob.orient[base + i])) for i in range(2)]
        outs = [e for e, s in ports if s * float(est[ES_MDOT, e]) > 0.0]
        ins = [e for e, s in ports if s * float(est[ES_MDOT, e]) <= 0.0]
        if len(outs) != 1 or len(ins) != 1:
            continue
        ht_in, ht_out = float(est[ES_HT, ins[0]]), float(est[ES_HT, outs[0]])
        if abs(ht_out - ht_in) > rel_tol * float(est[ES_C, ins[0]]) ** 2:
            edges.add(outs[0])
    return edges


def boundary_forcing(prob, x_bar, omega, est=None):
    """Right-hand side ``b(omega)`` for the explicitly-closed terminals.

    The forcing of each to-specify wave (a driven acoustic wave on the node row, incoming
    entropy on the inflow-side transport row); zero everywhere else.  Mirrors the rows
    :func:`stamp_boundaries` overwrites, via the same :func:`_terminal_closure`.

    Parameters
    ----------
    prob : CompiledProblem
        The compiled network.
    x_bar : ndarray
        Converged mean-flow state, shape ``(n_solve, E)``.
    omega : complex
        Angular frequency.
    est : ndarray, optional
        A mean edge-state table already recovered from ``x_bar``.  A sweep calls this once
        per frequency, so passing the table it already holds keeps a full state recovery --
        and on a reacting network its complex step -- out of the frequency loop.

    Returns
    -------
    ndarray
        The forcing vector, shape ``(n_col,)``, complex.
    """
    b = np.zeros(prob.n_col, dtype=np.complex128)
    node_bc = prob.node_bc
    if not node_bc:
        return b
    if est is None:
        est = states_table(prob, x_bar, caloric=True, acoustic=True)
    for t in find_terminals(prob):
        bc = node_bc[t.node] if t.node < len(node_bc) else None
        if bc is None or not getattr(bc, "stamps_terminal", False):
            continue
        for row, _cols, _coeff, rhs in _terminal_closure(prob, est, t, bc, omega, x_bar):
            b[row] = rhs
    return b


@dataclass
class StorageStamp:
    """One element's contribution to the storage block ``M`` (frozen at the mean state).

    Each ``(row, col, val)`` triplet adds ``i*omega*val`` onto ``A[row, col]`` -- the
    linearized transient accumulation ``d/dt integral_V U`` that vanishes at steady
    state.  ``vals`` are the frequency-independent storage coefficients (the
    ``i*omega`` is applied at assembly).  The contribution **adds** onto the rows
    ``J_alg`` already populates (it never overwrites them), exactly like the dynamic
    source ``S(omega)``; so a storage element's conservation row stays the converged
    jump plus its accumulation term.
    """

    node: int  # the storage element (for diagnostics)
    rows: np.ndarray  # int[k]  residual rows that accumulate storage
    cols: np.ndarray  # int[k]  columns ns*edge + v of the storage coefficients
    vals: np.ndarray  # complex[k]  the M-entries (i*omega applied at assembly)


def _cavity_storage(prob, est, n):
    """Compliance storage of a finite-volume cavity (:func:`~nefes.elements.catalog.cavity`).

    The cavity conserves mass: ``d/dt(rho_c V) = mass inflow``.  With the oriented port
    mass flow defined outward (the wall residual ``s0*mdot = 0`` of ``J_alg``) and the
    cavity gas compressing isentropically about the stagnant mean, the linearization is

        ``s0*mdot' + i*omega*V*drho' = 0``,   ``drho' = p'/c^2``,

    so the storage adds ``i*omega*(V/c^2)*p'`` onto the cavity's single mass row -- the
    lumped compliance ``C = V/(rho c^2)`` (the mass row ties ``mdot'`` to ``p'`` as
    ``mdot' = -i*omega*C*rho*p'``... i.e. volume velocity ``= i*omega*C*p'``).

    In the adiabatic compact limit the energy equation is *not* an independent store.
    The isentropic relation ``drho' = p'/c^2`` it supplies is taken straight into the mass
    storage here, which is why a single pressure-column entry suffices, and why the result is the
    same in the full three-wave and isentropic operators.
    ``c`` is the local sound speed, the equilibrium or frozen one for a reacting cavity, so the
    compliance carries the actual thermodynamics.
    A stagnant cavity exchanges no convected entropy or composition, since ``u ~ 0``, so those
    characteristics are not stored.
    """
    base = int(prob.row_ptr[n])
    e0 = int(prob.col_edge[base])
    pb = int(prob.npar_fptr[n])
    V = float(prob.npar_f[pb])  # cavity volume (catalog.cavity fparams[0])
    ns = int(prob.n_solve)
    c = float(est[ES_C, e0])
    r0 = int(prob.node_row_ptr[n])  # the cavity's single (mass) residual row
    cols = np.array([ns * e0 + 1], dtype=np.intp)  # the pressure column of the cavity edge
    vals = np.array([V / (c * c)], dtype=np.complex128)
    rows = np.array([r0], dtype=np.intp)
    return StorageStamp(node=n, rows=rows, cols=cols, vals=vals)


# fparams offset where each inline 2-port element's storage block
# ``[l_up, l_down, end_correction]`` begins (after the element's own physics params).
_INLINE_STORAGE_OFFSET = {
    ISEN_AREA_CHANGE: 0,  # fparams = [l_up, l_down, end]
    SUDDEN_AREA_CHANGE: 1,  # fparams = [cc, l_up, l_down, end]
    LOSS: 2,  # fparams = [K, ref_port, l_up, l_down, end]
    LINEAR_RESISTANCE: 1,  # fparams = [R, l_up, l_down, end]
}


def _inline_storage(prob, est, n):
    """Storage of an inline 2-port pressure element (area change / loss / resistance).

    The element's optional half-lengths ``l_up``/``l_down`` (catalog ``_storage_block``)
    give it both a **compliance** and an **inertance**:

    * **compliance** -- per-port reduced length on the mass row: each side stores
      ``l_i * A_i`` of gas, contributing ``+ l_i * A_i / c_i^2`` onto the mass row at that
      port's pressure column (the cavity's ``V/c^2``, distributed over the two ports that
      lie at *different* perturbation pressures);
    * **inertance** -- the series effective length ``L_eff = l_up + l_down + end_correction``
      on the pressure-drop row (``r0 + 1``), referenced to the throat (smaller) area:
      ``+ s0 * L_eff / A_ref`` onto the through-flow ``mdot`` column of port 0.  The sign
      ``s0 = orient[base]`` carries the port-0 orientation, because the Nefes pressure row is
      written in the upstream-minus-downstream sense with the through-flow ``-s0*mdot_e0``;
      the result is the reactive dual of the linear-resistance term ``-R*mdot_through``.

    ``end_correction`` adds to the inertance only (the entrained near-field mass the
    geometric length omits).  All lengths default to zero -> an empty stamp (a lengthless
    jump with no storage).
    """
    rid = int(prob.node_rid[n])
    off = _INLINE_STORAGE_OFFSET[rid]
    base = int(prob.row_ptr[n])
    pb = int(prob.npar_fptr[n])
    ns = int(prob.n_solve)
    e0 = int(prob.col_edge[base])
    s0 = int(prob.orient[base])
    e1 = int(prob.col_edge[base + 1])
    r_mass = int(prob.node_row_ptr[n])  # row 0: mass balance
    r_press = r_mass + 1  # row 1: the pressure-drop / momentum row
    l_up = float(prob.npar_f[pb + off])
    l_down = float(prob.npar_f[pb + off + 1])
    end = float(prob.npar_f[pb + off + 2])

    rows, cols, vals = [], [], []
    # compliance: per-port reduced length on the mass row (each port's pressure column)
    for e_i, l_i in ((e0, l_up), (e1, l_down)):
        if l_i > 0.0:
            A_i = float(est[ES_AREA, e_i])
            c_i = float(est[ES_C, e_i])
            rows.append(r_mass)
            cols.append(ns * e_i + 1)  # pressure variable
            vals.append(l_i * A_i / (c_i * c_i))
    # inertance: series effective length on the pressure row, throat-referenced
    L_eff = l_up + l_down + end
    if L_eff > 0.0:
        a0 = float(est[ES_AREA, e0])
        a1 = float(est[ES_AREA, e1])
        A_ref = a0 if a0 <= a1 else a1  # throat (smaller) area
        rows.append(r_press)
        cols.append(ns * e0 + 0)  # through-flow mass-flow variable of port 0
        vals.append(s0 * L_eff / A_ref)

    if not rows:
        return None
    return StorageStamp(
        node=n,
        rows=np.array(rows, dtype=np.intp),
        cols=np.array(cols, dtype=np.intp),
        vals=np.array(vals, dtype=np.complex128),
    )


def _manifold_storage(prob, est, n):
    """Chamber compliance of a finite-volume manifold (a
    :func:`~nefes.elements.catalog.junction` plenum).

    The manifold's ``fparams = [volume, recovery, *K]`` (catalog ``_manifold_block``) carry the
    chamber ``volume`` in slot 0: a non-zero volume is the lumped ``C = V/(rho c^2)``.  All ports
    share one node total pressure (the effective-``p_t`` coupling rows tie them), so it is a
    single ``+ V/c^2`` on the mass row at the port-0 pressure column -- the cavity rule with
    through-flow.

    A branch's neck inertance is not a manifold parameter: model it as an explicit neck duct
    on the branch (its inertance then rides ``P(omega)``).  ``volume = 0`` (the default) ->
    no storage.  Inert in the mean flow (storage is the ``i*omega*M`` block only).
    """
    pb = int(prob.npar_fptr[n])
    base = int(prob.row_ptr[n])
    ns = int(prob.n_solve)
    r0 = int(prob.node_row_ptr[n])  # the manifold's mass-balance row

    # compliance: chamber volume on the common (port-0) pressure column
    V = float(prob.npar_f[pb])  # junction chamber volume (catalog _manifold_block fparams[0])
    if V <= 0.0:
        return None
    e0 = int(prob.col_edge[base])
    c0 = float(est[ES_C, e0])
    return StorageStamp(
        node=n,
        rows=np.array([r0], dtype=np.intp),
        cols=np.array([ns * e0 + 1], dtype=np.intp),  # common pressure column
        vals=np.array([V / (c0 * c0)], dtype=np.complex128),
    )


# Per-element storage builders, keyed by residual id -- the extension point for the ``M``
# block.  A builder takes ``(prob, est, n)`` and returns a :class:`StorageStamp` (or
# ``None``).  Defined here, after the builders it references.
_STORAGE_BUILDERS = {
    CAVITY: _cavity_storage,
    ISEN_AREA_CHANGE: _inline_storage,
    SUDDEN_AREA_CHANGE: _inline_storage,
    LOSS: _inline_storage,
    LINEAR_RESISTANCE: _inline_storage,
    JUNCTION: _manifold_storage,
}


def build_storage_stamps(prob, x_bar):
    """Per-element storage stamps -- the contributors to the operator's ``M`` block.

    Iterates the network and asks each storage-bearing element (one registered in
    :data:`_STORAGE_BUILDERS` by residual id) for its ``d/dt integral_V U`` triplets at
    the frozen mean state ``x_bar``.

    Parameters
    ----------
    prob : CompiledProblem
        The compiled network.
    x_bar : ndarray
        Converged mean-flow solve state, shape ``(n_solve, E)``.

    Returns
    -------
    list of StorageStamp
        One per storage element (empty when the network carries none).
    """
    return storage_stamps_from_est(prob, states_table(prob, x_bar, caloric=False, acoustic=True))


def storage_stamps_from_est(prob, est):
    """Per-element storage stamps from a precomputed mean edge-state table ``est``.

    The frozen-mean half of :func:`build_storage_stamps` (which calls this after building
    ``est`` from ``x_bar``).  presented so the acoustic-power ledger can recover each
    element's ``M`` contribution from a solved field without re-deriving ``est``.
    """
    if not _STORAGE_BUILDERS:
        return []
    stamps = []
    for n in range(int(prob.n_nodes)):
        builder = _STORAGE_BUILDERS.get(int(prob.node_rid[n]))
        if builder is None:
            continue
        st = builder(prob, est, n)
        if st is not None and st.rows.size:
            stamps.append(st)
    return stamps


def build_storage(prob, x_bar):
    """Storage block ``M`` (the ``d/dt integral_V U`` term dropped at steady state).

    Assembles the per-element storage stamps (:func:`build_storage_stamps`) into the
    sparse operator block that enters ``A(omega)`` as ``i*omega*M``.  All-zero (an
    empty CSC) when the network carries no storage element, so the fast assembler can
    test ``M.nnz`` to skip the storage fill.

    Parameters
    ----------
    prob : CompiledProblem
        The compiled network.
    x_bar : ndarray
        Converged mean-flow solve state, shape ``(n_solve, E)``.

    Returns
    -------
    scipy.sparse.csc_matrix
        The storage block, shape ``(n_eq, n_col)``.
    """
    return build_storage_from_est(prob, states_table(prob, x_bar, caloric=False, acoustic=True))


def build_storage_from_est(prob, est):
    """Storage block ``M`` from a precomputed mean edge-state table ``est``.

    The frozen-mean half of :func:`build_storage`, which calls this after recovering ``est``.
    A table filled with the caloric columns as well serves here unchanged: this reads none of
    them, so one table can be shared with the builders that do.
    """
    n_eq, n_col = int(prob.n_eq), int(prob.n_col)
    stamps = storage_stamps_from_est(prob, est)
    if not stamps:
        return sp.csc_matrix((n_eq, n_col), dtype=np.complex128)
    rows = np.concatenate([st.rows for st in stamps])
    cols = np.concatenate([st.cols for st in stamps])
    vals = np.concatenate([st.vals for st in stamps]).astype(np.complex128)
    return sp.csc_matrix((vals, (rows, cols)), shape=(n_eq, n_col), dtype=np.complex128)
