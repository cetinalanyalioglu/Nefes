"""Edge-state recovery: the refresh DAG ``unknowns -> closure -> thermo -> flow``.

``recover_edge`` maps one edge's band-1 unknowns ``(mdot, p, h_t [, Z_el])`` and
its ``area`` to the full recovered state used by element residuals.  It is
dtype-generic and complex-step-safe: on the seeded (complex) path every derived
quantity is recomputed inline, never read back from a cache (a stale real value
would drop the imaginary seed).

The recovered state is packed into a fixed-width edge-state table column ``est[:, e]``, with
the slot layout below.
Slots ``0..ES_CP`` hold the state proper, filled inline by ``recover_edge``.
The two caloric-derivative slots, ``ES_DHDRHO`` and ``ES_DHDP``, are filled separately by
:func:`enrich_caloric` at a converged real state, because a reacting edge takes them from a
complex step of its closure, which cannot ride the already-seeded residual and Jacobian
recovery.
"""

import cython
import numpy as np

from .._backend import jit_kernels
from ..thermo.api import EQ_FROZEN, EQ_KERNEL, EQ_MARKER, PERFECT_GAS, thermo_state_warm
from ..thermo.edge_state import eq_frozen_state_ke, eq_kernel_state_ke_warm, eq_marker_state_ke_warm
from ..thermo.kernel import RU

if not cython.compiled:  # a compiled build cimports these instead
    from ..thermo.api import thermo_state, thermo_total_pressure
    from ..thermo.edge_state import KE_STATE_SLOTS
    from ._prim import kscratch, kzeros
    from .closure import closure_solve

# edge-state table (est) slot layout
ES_MDOT = 0
ES_P = 1
ES_HT = 2
ES_RHO = 3
ES_U = 4
ES_T = 5
ES_C = 6
ES_M = 7
ES_PT = 8
ES_AREA = 9
ES_W = 10  # mixture molar mass [kg/mol] (rho * R_u * T / p)
ES_CP = 11  # mixture specific heat [J/(kg K)], consistent with the local sound speed
ES_DHDRHO = 12  # caloric partial (dh/drho)_p [J m^3/kg^2] (filled by enrich_caloric)
ES_DHDP = 13  # caloric partial (dh/dp)_rho [m^3/kg] (filled by enrich_caloric)
NS_EST = 14


def _state_slot(cache, z):
    """The row's edge-state slot, at ``z``'s dtype, or a buffer of its own if too narrow.

    Every row is allocated wide enough for it -- the perfect-gas rows too, which carry
    nothing else -- so the fallback is for a caller that brought no row at all.
    """
    if cache.shape[0] >= KE_STATE_SLOTS:
        return kscratch(cache, cache.shape[0] - KE_STATE_SLOTS, 8, z)
    return kzeros(8, z)


def recover_edge(model_id, tf, ti, mdot, p, ht, area, Z_el, marker, out, nj_io):
    """Recover one edge's full state into ``out[0:NS_EST]`` (dtype-generic).

    For the reacting models the equilibrium/frozen solve is the dominant cost and
    yields ``(T, rho, c, W)`` in one call.  The kinetic-energy coupling
    ``h = h_t - u^2/2`` (``u = mdot/(rho A)``) is carried by an outer bracketed root
    on the static enthalpy wrapped around that solve (``eq_*_state_ke_*``), mirroring
    the perfect gas's density root, so every model recovers the exact static state.

    ``marker`` is the transported burnt-marker scalar; only the ``EQ_MARKER`` model reads
    it, to gate the frozen/equilibrium blend (the other models ignore it).

    ``nj_io`` is the per-edge equilibrium warm-start cache (a moles vector): the
    ``EQ_KERNEL`` / ``EQ_MARKER`` solve seeds from it and writes the converged composition
    back, so a nearby re-solve (the next Newton iterate or a complex-step Jacobian column)
    converges fast.  It only hints the solver -- the equilibrium is unique -- and is
    ignored (any size) by the perfect-gas and frozen branches.
    """
    # The state comes back through space the caller owns rather than in a tuple: this runs
    # for every edge of every residual evaluation, and the row already has room for it.
    st = _state_slot(nj_io, mdot)
    if model_id == PERFECT_GAS:
        # The closure writes into the tail of the same slot, which is what the state
        # producers use for their own results.
        closure_solve(model_id, tf, ti, mdot, p, ht, Z_el, area, st[4:8])
        rho = st[4]
        h = st[5]
        # The closure already converged the density; the state fills in the rest.
        thermo_state(model_id, tf, ti, Z_el, h, p, st)
    elif model_id == EQ_KERNEL:
        # reacting (equilibrium): warm-started solve with the outer kinetic-energy root
        eq_kernel_state_ke_warm(tf, ti, Z_el, mdot, p, ht, area, nj_io, st)
        rho = st[1]
    elif model_id == EQ_MARKER:
        # reacting (marker-gated): blend frozen (b=0) and equilibrium (b=1), each with its own KE root
        eq_marker_state_ke_warm(tf, ti, Z_el, marker, mdot, p, ht, area, nj_io, st)
        rho = st[1]
    else:
        # reacting (frozen): frozen solve with the outer kinetic-energy root
        eq_frozen_state_ke(tf, ti, Z_el, mdot, p, ht, area, nj_io, st)
        rho = st[1]
    T = st[0]
    c = st[2]
    W = st[3]
    u = mdot / (rho * area)
    M = u / c
    pt = thermo_total_pressure(model_id, tf, M, p, T, c, W)
    out[ES_MDOT] = mdot
    out[ES_P] = p
    out[ES_HT] = ht
    out[ES_RHO] = rho
    out[ES_U] = u
    out[ES_T] = T
    out[ES_C] = c
    out[ES_M] = M
    out[ES_PT] = pt
    out[ES_AREA] = area
    # Mixture molar mass and specific heat, derived from the recovered state (low-cost,
    # complex-step-safe).  gamma = c^2 rho / p is the local isentropic exponent (the
    # equilibrium one on an EQ_KERNEL edge, the frozen one on an EQ_FROZEN edge, since
    # ``c`` carries that basis); cp = c^2 / (T (gamma - 1)) = gamma R / (gamma - 1) is the
    # specific heat consistent with it (exact for a perfect gas).  W = rho R_u T / p.
    gamma = c * c * rho / p
    out[ES_W] = rho * RU * T / p
    out[ES_CP] = c * c / (T * (gamma - 1.0))


def recover_all(edge_model, tf, ti, x, area, n_elem, marker_row, est, nj_cache):
    """Recover every edge state into ``est[NS_EST, E]`` (per-edge thermo model).

    ``edge_model[e]`` selects the thermo model for edge ``e``, so a frozen, unburnt, approach
    edge and an equilibrium, burnt, edge can coexist in one network, with the flame element
    between them.
    ``marker_row`` is the band-1 row of the transported burnt marker, and it gates the
    ``EQ_MARKER`` blend per edge.
    It is ``< 0`` when the network carries no marker, as for a perfect gas or a hard-closure
    reacting network.
    ``nj_cache`` is the per-edge equilibrium warm-start cache, of shape ``(E, Ns + 1)`` holding
    moles and temperature, or ``(E, 0)`` to disable it.
    Row ``e`` seeds and stores edge ``e``'s converged state.
    """
    E = x.shape[1]
    has_marker = marker_row >= 0
    for e in range(E):
        Z_el = x[3 : 3 + n_elem, e]
        marker = x[marker_row, e] if has_marker else x[2, e] * 0.0
        # The two views are named rather than sliced in the call: a slice written there is
        # not something a generic kernel can take a form from.
        out = est[:, e]
        seed = nj_cache[e]
        recover_edge(edge_model[e], tf, ti, x[0, e], x[1, e], x[2, e], area[e], Z_el, marker, out, seed)


def enrich_caloric(edge_model, tf, ti, x, est, n_elem, marker_row, nj_cache=None):
    """Fill the caloric-derivative columns ``ES_DHDRHO``/``ES_DHDP`` of ``est`` per edge.

    The perturbation network needs each edge's caloric coupling
    ``dh_t = a d_rho + u d_u + b d_p``, with ``a = (dh/drho)_p`` and ``b = (dh/dp)_rho``.
    Those are the two model-dependent partials of static enthalpy, since ``m = u`` is kinematic
    and already ``ES_U``.
    Each edge's own thermo model supplies them.
    A perfect-gas edge gives the closed form ``(-K p/rho^2, K/rho)`` with ``K = cp/R``.
    A reacting edge gives a complex step of its converged closure at the static enthalpy
    ``h = h_t - u^2/2``, the state ``J_alg`` linearizes about, with the equilibrium composition
    free to shift.

    Runs on a **real** (converged) state: it complex-steps ``thermo_state`` internally, so it
    cannot be folded into the already-seeded residual/Jacobian recovery.  ``est`` must already
    carry the recovered state (:func:`recover_all`); this only writes the two caloric slots.

    Parameters
    ----------
    edge_model : ndarray
        Per-edge thermo-model id (as :func:`recover_all`).
    tf, ti : ndarray
        Thermo float/int config.
    x : ndarray
        Converged solve state, shape ``(n_solve, E)``.
    est : ndarray
        Edge-state table ``(NS_EST, E)`` from :func:`recover_all`; modified in place.
    n_elem : int
        Number of transported elemental scalars.
    marker_row : int
        Band-1 row of the burnt marker (``< 0`` if none); gates the ``EQ_MARKER`` blend.
    nj_cache : ndarray, optional
        Per-edge equilibrium warm start ``(E, Np + 3)``, as :func:`recover_all` takes.  Each
        complex step below re-solves the edge's equilibrium at the state it just converged
        to, so seeding from that costs the solve a step or two instead of a cold start; the
        saving grows with the product slate.  ``None`` (default) starts cold.
    """
    K = float(tf[0]) / float(tf[1])  # perfect-gas cp/R (that model's own caloric constant)
    E = est.shape[1]
    has_marker = marker_row >= 0
    d = 1e-30
    no_cache = np.zeros(0)
    for e in range(E):
        mid = int(edge_model[e])
        rho = float(est[ES_RHO, e])
        u = float(est[ES_U, e])
        p = float(est[ES_P, e])
        if mid == PERFECT_GAS:
            est[ES_DHDRHO, e] = -K * p / rho**2
            est[ES_DHDP, e] = K / rho
            continue
        # A marker-gated edge is bimodal at convergence (marker ~ 0 or 1); its caloric
        # derivatives equal the dominant pure closure's (the gate depends on the marker, not
        # on rho/h/p).  Map EQ_MARKER to that closure for the step.
        eff = mid
        if mid == EQ_MARKER:
            b_mark = float(x[marker_row, e]) if has_marker else 0.0
            eff = EQ_KERNEL if b_mark >= 0.5 else EQ_FROZEN
        # reacting: rho = rho(xi, h, p) at the *static* enthalpy h = h_t - u^2/2; invert
        # (dh/drho)_p, (dh/dp)_rho there by complex step of the converged closure.
        xi = np.ascontiguousarray(x[3 : 3 + n_elem, e]).astype(np.complex128)
        h_static = complex(float(x[2, e]) - 0.5 * u * u)
        seed = no_cache if nj_cache is None else nj_cache[e]
        probe = kzeros(8, 1j)
        thermo_state_warm(eff, tf, ti, xi, h_static + 1j * d, complex(p), seed, probe)
        drho_dh = probe[1].imag / d
        thermo_state_warm(eff, tf, ti, xi, h_static + 0j, p + 1j * d, seed, probe)
        drho_dp = probe[1].imag / d
        est[ES_DHDRHO, e] = 1.0 / drho_dh
        est[ES_DHDP, e] = -drho_dp / drho_dh


def frozen_acoustic(edge_model, tf, ti, x, est, marker_row, nj_cache):
    """Rewrite the acoustic slots of ``est`` at frozen composition, in place.

    A reacting edge recovers the **equilibrium** sound speed: a passing wave displaces the
    equilibrium composition and the composition follows it, which is the low-frequency limit.
    Where the chemical relaxation time is long against the acoustic period the composition does
    not move, and the frozen value is the right one.  This replaces ``ES_C`` with it and re-derives
    ``ES_CP``, ``ES_DHDRHO`` and ``ES_DHDP`` from it by the same relations
    :func:`recover_edge` and :func:`enrich_caloric` use, so the four stay mutually consistent.

    The sound speed itself comes from :func:`~nefes.thermo.kernel.frozen_sound_speed`, the one
    place it is formed; the gas block alone carries ``cp`` and ``ntot``, as it does in
    :func:`~nefes.thermo.kernel.equilibrium_sound_speed`, so any condensed phase stays frozen at
    acoustic frequency in both.

    Only the equilibrium legs are touched.  A perfect gas, an ``EQ_FROZEN`` edge and the unburnt
    side of a marker-gated edge already carry a fixed composition, so their recovered ``ES_C`` is
    a frozen value already.

    Runs on a **real** converged state, after :func:`recover_all` has filled ``nj_cache`` with the
    converged product moles, and after :func:`enrich_caloric` (which writes two of the same slots).

    Parameters
    ----------
    edge_model : ndarray
        Per-edge thermo-model id (as :func:`recover_all`).
    tf, ti : ndarray
        Thermo float/int config.
    x : ndarray
        Converged solve state, shape ``(n_solve, E)``.
    est : ndarray
        Edge-state table ``(NS_EST, E)``, already populated; modified in place.
    marker_row : int
        Band-1 row of the burnt marker (``< 0`` if none); selects the leg of an ``EQ_MARKER`` edge.
    nj_cache : ndarray
        Per-edge warm cache from the recovery, whose first ``Np`` slots are the converged product
        moles [mol/kg].  Required: without it there is no composition to freeze.
    """
    from ..thermo.edge_state import _product_base
    from ..thermo.kernel import _mix_cp_h, frozen_sound_speed

    if nj_cache is None or len(ti) < 8:
        return
    Ne, Ns, MI, MIm1, Nf, K, Np, Ng = (int(v) for v in ti[:8])
    if Ng < 1:
        return
    # The product NASA block, gas species only: prod_A, then the coefficients, then the breakpoints.
    o = _product_base(ti) + Ne * Np
    coeffs = np.ascontiguousarray(np.asarray(tf[o : o + Np * MI * 9]).reshape(Np, MI, 9)[:Ng])
    o += Np * MI * 9
    tint = np.ascontiguousarray(np.asarray(tf[o : o + Np * MIm1]).reshape(Np, MIm1)[:Ng])

    has_marker = marker_row >= 0
    scr = np.zeros(2)
    for e in range(est.shape[1]):
        mid = int(edge_model[e])
        if mid != EQ_KERNEL and mid != EQ_MARKER:
            continue  # perfect gas / EQ_FROZEN: the composition is fixed already
        if mid == EQ_MARKER:
            b_mark = float(x[marker_row, e]) if has_marker else 0.0
            if b_mark < 0.5:
                continue  # unburnt leg: recovered frozen already
        nj = np.ascontiguousarray(np.asarray(nj_cache[e][:Ng], dtype=np.float64))
        ntot = float(nj.sum())
        if not ntot > 0.0:
            continue
        T = float(est[ES_T, e])
        p = float(est[ES_P, e])
        rho = float(est[ES_RHO, e])
        _mix_cp_h(coeffs, tint, nj, T, scr)
        c = frozen_sound_speed(RU * scr[0], RU * ntot, T)
        # Re-derive the rest exactly as recover_edge and enrich_caloric do, off the new ``c``.
        gamma = c * c * rho / p
        cp = c * c / (T * (gamma - 1.0))
        K_cal = cp * rho * T / p  # cp/R with R = p/(rho T), the perfect-gas K of enrich_caloric
        est[ES_C, e] = c
        est[ES_M, e] = est[ES_U, e] / c
        est[ES_CP, e] = cp
        est[ES_DHDRHO, e] = -K_cal * p / (rho * rho)
        est[ES_DHDP, e] = K_cal / rho


# See :func:`nefes._backend.jit_kernels`.  ``enrich_caloric`` is absent: it runs once per
# converged solution rather than once per residual, and is numpy work rather than kernel work.
jit_kernels(__name__, ("_state_slot", "recover_edge", "recover_all"))

if cython.compiled:
    # The table's row indices are C constants when compiled, and a C constant cannot be read
    # from outside the module.  They are part of this module's interface -- every element
    # kernel, stamp and report reads the state table by them -- so they are published again.
    globals().update(
        ES_MDOT=ES_MDOT,
        ES_P=ES_P,
        ES_HT=ES_HT,
        ES_RHO=ES_RHO,
        ES_U=ES_U,
        ES_T=ES_T,
        ES_C=ES_C,
        ES_M=ES_M,
        ES_PT=ES_PT,
        ES_AREA=ES_AREA,
        ES_W=ES_W,
        ES_CP=ES_CP,
        ES_DHDRHO=ES_DHDRHO,
        ES_DHDP=ES_DHDP,
        NS_EST=NS_EST,
    )
