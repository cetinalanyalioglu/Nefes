"""Equilibrium warm-start: identical results, fewer Newton steps.

The per-edge HP-equilibrium solve is the dominant reacting cost.  Two mechanisms keep it cheap:

* the recovery folds the closure's static density into a single equilibrium solve, so the
  reacting edge runs the equilibrium once (closure + thermo state together);
* the Jacobian seeds each complex-step column's equilibrium from the freshly recovered base
  composition *and* temperature, so it converges in a couple of Newton steps;
* the same cache seeds the outer kinetic-energy density root -- one density per leg -- so its
  bracket opens next to the answer instead of at the quiescent density.

All three are pure speed: the HP equilibrium is unique and the density root is bracketed either
way, so the converged state -- and the assembled residual and Jacobian -- are independent of the
warm start.
"""

import numpy as np
import pytest

from nefes.assembly import assemble
from nefes.chem.composition import equivalence_ratio_mixture
from nefes.elements import catalog as cat
from nefes.shell import Network
from nefes.thermo import edge_state
from nefes.thermo.api import EQ_FROZEN, EQ_KERNEL
from nefes.thermo.configure import equilibrium
from nefes.thermo.edge_state import KE_STATE_SLOTS
from nefes.thermo.kernel import equil_scratch_len
from tests._probe import state_of

thermo = pytest.importorskip("nefes.thermo")


@pytest.fixture(scope="module")
def reacting_solution():
    lib = thermo.SpeciesSet.from_cea(species=["H2", "O2", "N2", "H2O", "OH", "H", "O", "HO2", "NO"])
    mix = equivalence_ratio_mixture({"H2": 1.0}, {"O2": 0.21, "N2": 0.79}, 1.0, species_set=lib)
    net = Network(equilibrium(lib), p_ref=101325.0, T_ref=300.0, mdot_ref=1.0, h_ref=1.0e6)
    net.add(cat.mass_flow_inlet(1.0, 300.0, composition=mix, basis="mole"))
    net.add(cat.equilibrium_flame())
    net.add(cat.duct(0.3))
    net.add(cat.pressure_outlet(101325.0, Tt_backflow=300.0, composition=mix, basis="mole"))
    net.connect(0, 1, 0.05, edge_model=EQ_FROZEN)
    net.connect(1, 2, 0.05, edge_model=EQ_KERNEL)
    net.connect(2, 3, 0.05, edge_model=EQ_KERNEL)
    sol = net.solve()
    assert sol.converged
    return sol


def test_reacting_solve_converges(reacting_solution):
    # The headline path still solves cleanly with the warm-started Jacobian.
    assert reacting_solution.converged
    T = reacting_solution.table()[5]  # ES_T
    assert T[1] > 2000.0  # the burnt edge is hot (H2/air flame)


def test_jacobian_is_invariant_to_the_warm_start(reacting_solution, monkeypatch):
    """The warm start changes only the iteration count -- the assembled Jacobian is identical."""
    prob, x = reacting_solution.problem, reacting_solution.x
    J_warm = assemble.jacobian(prob, x, 1e-4, 1e-6).toarray()

    # disable the warm start (an (E, 0) cache): the Jacobian must come out the same to round-off
    monkeypatch.setattr(assemble, "_warm_cache", lambda p: np.zeros((p.n_edges, 0)))
    J_cold = assemble.jacobian(prob, x, 1e-4, 1e-6).toarray()

    assert np.allclose(J_warm, J_cold, rtol=1e-7, atol=1e-8)


def test_residual_is_invariant_to_the_warm_start(reacting_solution, monkeypatch):
    """The residual is deterministic, and the same with the warm start disabled."""
    prob, x = reacting_solution.problem, reacting_solution.x
    R1 = assemble.residual(prob, x, 1e-4, 1e-6)
    R2 = assemble.residual(prob, x, 1e-4, 1e-6)
    assert np.allclose(R1, R2, rtol=0.0, atol=0.0)  # bit-for-bit deterministic
    # at the converged state the (raw, unscaled) residual is small
    assert np.max(np.abs(R1)) < 1e-3

    monkeypatch.setattr(assemble, "_warm_cache", lambda p: np.zeros((p.n_edges, 0)))
    R_cold = assemble.residual(prob, x, 1e-4, 1e-6)
    assert np.allclose(R1, R_cold, rtol=1e-9, atol=1e-9)


def test_cache_carries_moles_temperature_and_a_density_per_leg(reacting_solution):
    # Np product moles + the temperature, then one kinetic-energy density seed per leg,
    # then the equilibrium engine's working space -- which the caller owns so that the
    # engine allocates nothing per solve.
    prob = reacting_solution.problem
    cache = assemble._warm_cache(prob)
    seeds = int(prob.ti[6]) + 3
    scratch = int(equil_scratch_len(int(prob.ti[6]), int(prob.ti[0]), int(prob.ti[7])))
    # ...and the tail the recovered states are written through, since a producer
    # writes into its caller's space rather than returning a tuple.
    assert cache.shape == (prob.n_edges, seeds + scratch + KE_STATE_SLOTS)
    assert scratch > 0


def _burnt(prob, cache, sol, e=0):
    """One equilibrium state of edge ``e``, solved through ``cache``."""
    xi, _mdot, p, ht, _area = _edge_inputs(sol, e)
    Z = np.ascontiguousarray(edge_state._xi_to_Z(prob.tf, prob.ti, np.ascontiguousarray(xi)))
    return state_of(edge_state.eq_kernel_state_from_Z_warm, prob.tf, prob.ti, Z, ht, p, cache)


def test_the_state_does_not_depend_on_who_owns_the_working_space(reacting_solution):
    """The same answer whether the engine is handed its working arrays or reaches for them.

    Owning the space is what stops the engine allocating a dozen arrays per solve, which on
    a network solved thousands of times costs more than the arithmetic in them.  It must buy
    nothing but time: the space is written before it is read, so what it held before cannot
    reach the answer.
    """
    prob = reacting_solution.problem
    wide = assemble._warm_cache(prob)[0]
    narrow = wide[0 : int(prob.ti[6]) + 3].copy()  # too small to hold it; the engine allocates

    owned = _burnt(prob, wide, reacting_solution)
    allocated = _burnt(prob, narrow, reacting_solution)
    assert np.allclose(np.array(owned), np.array(allocated), rtol=0, atol=0)


def test_a_used_buffer_answers_as_a_fresh_one_does(reacting_solution):
    """Nothing a previous solve left in the space can reach the next one's answer.

    A reused buffer arrives full of the last solve's numbers, and the two places that read
    before writing -- the condensed corrections in the damping factor, and the condensed
    rows of the sensitivity right-hand side -- are cleared for exactly that reason.
    """
    prob = reacting_solution.problem
    fresh = assemble._warm_cache(prob)[0]
    used = assemble._warm_cache(prob)[0]

    # Dirty every slot behind the seeds, as a solve of a quite different edge would.
    used[int(prob.ti[6]) + 3 :] = 1.0e3

    assert np.allclose(
        np.array(_burnt(prob, fresh, reacting_solution)),
        np.array(_burnt(prob, used, reacting_solution)),
        rtol=0,
        atol=0,
    )


def _edge_inputs(sol, e):
    """The real closure inputs ``(xi, mdot, p, ht, area)`` of edge ``e``."""
    prob, x = sol.problem, np.ascontiguousarray(sol.x)
    xi = np.ascontiguousarray(x[3 : 3 + prob.n_elem, e])
    return xi, float(x[0, e]), float(x[1, e]), float(x[2, e]), float(prob.area[e])


@pytest.mark.parametrize("scale", [0.0, 0.5, 1.0, 2.0, 4.0])
def test_kinetic_energy_root_is_invariant_to_the_density_seed(reacting_solution, scale):
    """Opening the bracket at a cached density reaches the same root as the quiescent one.

    Swept over mass flow (``scale``) so the check covers the quiescent limit, the solved
    state, and the high-flux end where the kinetic-energy term stops being a small
    correction and the root's sensitivity to density is weakest.
    """
    prob = reacting_solution.problem
    rho_slot = int(prob.ti[6]) + 1
    width = int(prob.ti[6]) + 3
    for e in range(prob.n_edges):
        xi, mdot, p, ht, area = _edge_inputs(reacting_solution, e)
        mdot *= scale
        args = (0, prob.tf, prob.ti, xi, mdot, p, ht, area)

        h_cold = edge_state._ke_root_real(*args, np.zeros(0))  # no cache at all
        warm = np.zeros(width)
        edge_state._ke_root_real(*args, warm)  # populates the density seed
        h_warm = edge_state._ke_root_real(*args, warm)  # ... and re-solves from it
        assert h_warm == pytest.approx(h_cold, rel=1e-9, abs=1e-6)

        # A seed the solve has moved away from must land the same root either by widening the
        # bracket around it (the near case) or by falling back to the quiescent bracket (the
        # far case, past the widening ceiling -- where an unbounded search would otherwise be
        # free to straddle the dense supersonic root at high flux).
        for stale_factor in (1.1, 10.0):
            stale = np.zeros(width)
            stale[rho_slot] = stale_factor * max(warm[rho_slot], 1e-3)
            assert edge_state._ke_root_real(*args, stale) == pytest.approx(h_cold, rel=1e-9, abs=1e-6)


def test_the_state_table_is_recovered_once_per_solution(reacting_solution, monkeypatch):
    """Repeated reads reuse the recovered table instead of re-running every closure."""
    from nefes.shell import network as shell

    first = reacting_solution.table()
    calls = []
    real = shell.states_table

    def counted(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(shell, "states_table", counted)
    again = reacting_solution.table()
    fields = [reacting_solution.field(n) for n in ("T", "rho", "c", "p_t")]
    assert not calls  # nothing recovered a second time
    assert np.array_equal(first, again)
    for name, got in zip(("T", "rho", "c", "p_t"), fields):
        assert np.array_equal(got, first[shell._EDGE_FIELDS[name], :])


def test_each_solution_carries_its_own_state_table(reacting_solution):
    """A second solve of the same network reports its own state, not the first one's."""
    net = reacting_solution.network
    other = net.solve()
    assert other is not reacting_solution
    assert np.allclose(other.table(), reacting_solution.table(), rtol=1e-9, atol=1e-9)
    # and the cache is per solution, not shared through the class
    assert other.table() is not reacting_solution.table()


def test_each_leg_seeds_its_own_density(reacting_solution):
    """The frozen and equilibrium legs cache separate densities, not a shared one."""
    prob = reacting_solution.problem
    np_products = int(prob.ti[6])
    xi, mdot, p, ht, area = _edge_inputs(reacting_solution, 1)  # a burnt edge: the legs differ
    cache = np.zeros(np_products + 3)
    edge_state._ke_root_real(0, prob.tf, prob.ti, xi, mdot, p, ht, area, cache)  # equilibrium leg
    edge_state._ke_root_real(1, prob.tf, prob.ti, xi, mdot, p, ht, area, cache)  # frozen leg
    rho_eq = cache[np_products + 1]
    rho_frozen = cache[np_products + 2]
    assert rho_eq > 0.0 and rho_frozen > 0.0
    # the burnt gas is far hotter, hence far lighter, than the same mixture unburnt
    assert rho_frozen > 2.0 * rho_eq
