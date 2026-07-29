"""Residual assembly and the sparse complex-step Jacobian.

Headline check: the sparse seeded Jacobian equals a dense reference Jacobian
(full re-eval per column) to ~1e-9, which simultaneously proves the sparsity
pattern contains every true nonzero (any nonzero outside the pattern would make
the sparse matrix disagree with the dense one).

The same comparison carries a second meaning on a reacting network.  There the sparse
path reuses one working space across every column of an edge and re-seeds the
equilibrium solve from the last converged composition, while the dense reference
re-evaluates the whole residual per column from a working space of its own.  Agreement
between them is what says the reuse leaves nothing of one column behind in the next.
"""

import numpy as np
import pytest

from nefes.assembly.assemble import _warm_cache, jacobian, jacobian_dense, residual
from nefes.assembly.recover import NS_EST, recover_all
from nefes.chem.composition import equivalence_ratio_mixture
from nefes.elements import catalog as cat
from nefes.shell import Network
from nefes.shell.build import build_problem
from nefes.thermo import SpeciesSet
from nefes.thermo.api import EQ_FROZEN, EQ_KERNEL, EQ_MARKER
from nefes.thermo.configure import equilibrium, perfect_gas

R_AIR, GAMMA = 287.0, 1.4
CP = GAMMA * R_AIR / (GAMMA - 1.0)
EPS = 1e-3 * 40.0
EPS_FB = 1e-5

# The equilibrium Newton solve converges to this, so two solves of the same edge started
# from different compositions agree to about it and no better.
EQUIL_TOL = 1.0e-11


def _chain():
    cfg = perfect_gas(R_AIR, GAMMA)
    elements = [
        cat.mass_flow_inlet(30.0, 300.0),
        cat.isentropic_area_change(),
        cat.sudden_area_change(),
        cat.loss(2.0),
        cat.duct(),
        cat.pressure_outlet(9.0e4),
    ]
    edges = [
        (0, 1, 0.25),
        (1, 2, 0.20),
        (2, 3, 0.18),
        (3, 4, 0.18),  # loss: constant area
        (4, 5, 0.18),  # duct: constant area
    ]
    prob = build_problem(cfg, elements, edges, mdot_ref=40.0, p_ref=101325.0, h_ref=CP * 300.0)
    return prob


def _branch():
    cfg = perfect_gas(R_AIR, GAMMA)
    elements = [
        cat.mass_flow_inlet(30.0, 300.0),
        cat.junction(),
        cat.loss(1.5),
        cat.loss(3.0),
        cat.junction(),
        cat.pressure_outlet(9.0e4),
    ]
    edges = [
        (0, 1, 0.25),
        (1, 2, 0.20),
        (1, 3, 0.20),
        (2, 4, 0.20),  # loss: constant area
        (3, 4, 0.20),  # loss: constant area
        (4, 5, 0.30),
    ]
    prob = build_problem(cfg, elements, edges, mdot_ref=40.0, p_ref=101325.0, h_ref=CP * 300.0)
    return prob


def _reacting():
    """A solved CH4/air network carrying all three reacting edge closures.

    Frozen on the approach, equilibrium after the flame, and one marker-gated edge, so the
    comparison covers every path that takes working space from the caller.  Returned with
    its converged state, since the reacting closures are only meaningful near one.
    """
    lib = SpeciesSet.from_cea(species=["CH4", "O2", "N2", "CO2", "H2O", "CO", "H2", "OH", "O", "H"])
    mix = equivalence_ratio_mixture({"CH4": 1.0}, {"O2": 0.21, "N2": 0.79}, 0.8, species_set=lib)

    net = Network(equilibrium(lib), p_ref=101325.0, T_ref=300.0, mdot_ref=1.0, h_ref=1e6)
    net.add(cat.mass_flow_inlet(1.0, 300.0, composition=mix, basis="mole"))
    net.add(cat.equilibrium_flame())
    net.add(cat.duct(0.3))
    net.add(cat.loss(2.0))
    net.add(cat.pressure_outlet(101325.0, Tt_backflow=300.0, composition=mix, basis="mole"))
    net.connect(0, 1, 0.05, edge_model=EQ_FROZEN)
    net.connect(1, 2, 0.05, edge_model=EQ_KERNEL)
    net.connect(2, 3, 0.05, edge_model=EQ_MARKER)
    net.connect(3, 4, 0.05, edge_model=EQ_KERNEL)

    sol = net.solve()
    assert sol.converged
    prob = net.compile()
    return prob, np.asarray(sol.result.x).reshape(prob.n_solve, prob.n_edges)


def _state(prob, mdots):
    x = np.zeros((3, prob.n_edges))
    x[0, :] = mdots
    x[1, :] = 1.0e5
    x[2, :] = CP * 305.0
    return x


@pytest.mark.parametrize("build", [_chain, _branch])
def test_sparse_jacobian_matches_dense(build):
    prob = build()
    rng = np.random.default_rng(0)
    mdots = rng.uniform(-20.0, 25.0, size=prob.n_edges)
    mdots[0] = 28.0  # keep the inlet edge clearly forward
    x = _state(prob, mdots)

    Js = jacobian(prob, x, EPS, EPS_FB).toarray()
    Jd = jacobian_dense(prob, x, EPS, EPS_FB)
    assert np.allclose(Js, Jd, rtol=1e-7, atol=1e-6)


def test_reacting_sparse_jacobian_matches_dense():
    """The same headline check where the working space is reused across columns."""
    prob, x = _reacting()
    eps = 1e-3 * 1.0

    Js = jacobian(prob, x, eps, EPS_FB).toarray()
    Jd = jacobian_dense(prob, x, eps, EPS_FB)
    assert np.allclose(Js, Jd, rtol=1e-7, atol=1e-7 * np.abs(Jd).max())

    # Off the solution as well: a converged state is a soft place to compare, since every
    # edge is then already at the composition its warm start holds.
    rng = np.random.default_rng(3)
    xp = x * (1.0 + 0.02 * rng.standard_normal(x.shape))
    Jsp = jacobian(prob, xp, eps, EPS_FB).toarray()
    Jdp = jacobian_dense(prob, xp, eps, EPS_FB)
    assert np.allclose(Jsp, Jdp, rtol=1e-7, atol=1e-7 * np.abs(Jdp).max())


def test_recovery_does_not_depend_on_what_the_working_space_last_held():
    """A recovered state must be a function of the state asked for, and of nothing else.

    The working space is the caller's and is reused, and the equilibrium warm start in it is
    deliberately carried from one call to the next.  So recovering a foreign state first is
    allowed to move the answer, but only by as much as the equilibrium solve's own tolerance:
    anything larger is a field the reuse failed to overwrite.
    """
    prob, x_b = _reacting()

    # A state far from the converged one: hotter, at another pressure, flowing harder.
    x_a = x_b.copy()
    x_a[0] *= 1.6
    x_a[1] *= 0.75
    x_a[2] *= 1.30
    x_a[3:] = x_a[3:] * 0.85 + 0.05

    def recovered(states):
        """Recover each state in turn through one working space; return the last result."""
        ws = _warm_cache(prob)
        for state in states:
            est = np.zeros((NS_EST, prob.n_edges))
            recover_all(
                prob.edge_model,
                prob.tf,
                prob.ti,
                np.ascontiguousarray(state),
                prob.area,
                prob.n_elem,
                prob.marker_row,
                est,
                ws,
            )
        return est

    fresh = recovered([x_b])
    for history in ([x_a, x_b], [x_a, x_b, x_a, x_a, x_b]):
        got = recovered(history)
        assert np.allclose(got, fresh, rtol=EQUIL_TOL, atol=EQUIL_TOL * (np.abs(fresh).max() + 1.0))

    # One level up, the two assembly entry points own their working space rather than
    # inheriting it, so a foreign call between two identical ones changes nothing at all.
    r_first = residual(prob, x_b, EPS, EPS_FB)
    residual(prob, x_a, EPS, EPS_FB)
    assert np.array_equal(residual(prob, x_b, EPS, EPS_FB), r_first)

    j_first = jacobian(prob, x_b, EPS, EPS_FB).toarray()
    jacobian(prob, x_a, EPS, EPS_FB)
    assert np.array_equal(jacobian(prob, x_b, EPS, EPS_FB).toarray(), j_first)


@pytest.mark.parametrize("build", [_chain, _branch])
def test_jacobian_square_and_finite(build):
    prob = build()
    x = _state(prob, np.full(prob.n_edges, 5.0))
    J = jacobian(prob, x, EPS, EPS_FB)
    assert J.shape == (3 * prob.n_edges, 3 * prob.n_edges)
    assert np.all(np.isfinite(J.toarray()))


def test_mass_balance_rows_are_exact():
    # At a divergence-free state, mass-balance rows must vanish identically.
    prob = _chain()  # series chain -> mdot equal on every edge conserves mass
    x = _state(prob, np.full(prob.n_edges, 12.0))
    R = residual(prob, x, EPS, EPS_FB)
    # node 1 (iac) mass row is its first equation row:
    r0 = prob.node_row_ptr[1]
    assert abs(R[r0]) < 1e-10


def test_residual_c1_through_zero_flow():
    # The transport row's mdot dependence (smooth upwind) must be C1 at mdot=0:
    # complex-step derivative just below and just above 0 nearly coincide.
    prob = _chain()
    x = _state(prob, np.full(prob.n_edges, 6.0))

    def dRdmdot_edge2(m0):
        xc = x.astype(np.complex128)
        xc[0, 2] = complex(m0, 1e-30)
        R = residual(prob, xc, EPS, EPS_FB)
        return R.imag / 1e-30

    d_lo = dRdmdot_edge2(-1e-4)
    d_hi = dRdmdot_edge2(+1e-4)
    assert np.allclose(d_lo, d_hi, atol=1e-3 * (np.abs(d_hi).max() + 1.0))
