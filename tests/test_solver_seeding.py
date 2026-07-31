"""The flow scale the mean-flow seed is built from, and the recoveries a failed solve tries."""

import warnings

import numpy as np
import pytest

from nefes.assembly.recover import ES_MDOT, ES_P
from nefes.elements import catalog as cat
from nefes.shell.network import Network
from nefes.solver import solve
from nefes.solver.control import KAPPA_STAGES, SEED_MDOT_FRACTION, _recoveries, initial_guess
from nefes.solver.report import states_table
from nefes.solver.throughput import SHRINK_FLOOR, _critical_flux, seed_mdot_scale, throughput_bound
from nefes.thermo.configure import perfect_gas

R_AIR, GAMMA = 287.0, 1.4
CP = GAMMA * R_AIR / (GAMMA - 1.0)
P_OUT = 101325.0
GAS = perfect_gas(R_AIR, GAMMA)


def _quiet(fn, *args, **kw):
    """Run without the near-choke and scope warnings a deliberately hard case raises."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kw)


def _series(n_restrictions, pressure_ratio, throat=2e-5, area=1e-3):
    """A feed discharging to atmosphere through ``n_restrictions`` orifices in series."""
    net = Network(gas=GAS, p_ref=P_OUT, T_ref=300.0)
    prev = net.add(cat.total_pressure_inlet(pressure_ratio * P_OUT, 300.0, name="feed"))
    for i in range(n_restrictions):
        el = net.add(cat.orifice(throat, name=f"o{i}"))
        net.connect(prev, el, area)
        prev = el
    net.connect(prev, net.add(cat.pressure_outlet(P_OUT, name="dump")), area)
    return net


def _bleed_network(a_main=0.05, a_bleed=1e-4):
    """One feed splitting into a wide main passage and a narrow bleed, each to its own outlet."""
    net = Network(gas=GAS, p_ref=P_OUT, T_ref=300.0)
    feed = net.add(cat.total_pressure_inlet(2.0 * P_OUT, 300.0, name="feed"))
    tee = net.add(cat.junction(name="tee"))
    main = net.add(cat.pressure_outlet(P_OUT, name="main"))
    bleed = net.add(cat.pressure_outlet(P_OUT, name="bleed"))
    net.connect(feed, tee, a_main)
    net.connect(tee, main, a_main)
    net.connect(tee, bleed, a_bleed)
    return net


def test_throughput_bound_routes_around_a_narrow_bleed():
    """The bound is the tightest cut, not the tightest edge: a bleed does not limit the network."""
    a_main, a_bleed = 0.05, 1e-4
    prob = _bleed_network(a_main, a_bleed).compile()
    flux = _critical_flux(2.0 * P_OUT, CP * 300.0, CP, R_AIR)
    bound = throughput_bound(prob)
    # severing the feed edge is the cheapest cut, so the wide passage sets the bound
    assert bound == pytest.approx(a_main * flux, rel=1e-12)
    assert bound > 100.0 * a_bleed * flux


def test_throughput_bound_is_the_series_throat():
    """With one passage in series, the bound is the tightest edge on it."""
    net = Network(gas=GAS, p_ref=P_OUT, T_ref=300.0)
    feed = net.add(cat.total_pressure_inlet(2.0 * P_OUT, 300.0))
    throat = net.add(cat.isentropic_area_change())
    out = net.add(cat.pressure_outlet(P_OUT))
    net.connect(feed, throat, 0.02)
    net.connect(throat, out, 5e-4)
    prob = net.compile()
    flux = _critical_flux(2.0 * P_OUT, CP * 300.0, CP, R_AIR)
    assert throughput_bound(prob) == pytest.approx(5e-4 * flux, rel=1e-12)


def test_throughput_bound_is_infinite_without_a_pressure_boundary():
    """A network whose only pressure relation is a choked throat leaves the estimate alone."""
    net = Network(gas=GAS, p_ref=P_OUT, T_ref=300.0)
    feed = net.add(cat.mass_flow_inlet(0.5, 300.0))
    duct = net.add(cat.duct(0.1))
    out = net.add(cat.choked_nozzle_outlet(1e-3))
    net.connect(feed, duct, 0.01)
    net.connect(duct, out, 0.01)
    prob = net.compile()
    assert throughput_bound(prob) == float("inf")
    assert seed_mdot_scale(prob) == pytest.approx(float(prob.var_scale[0]), rel=1e-12)


def test_seed_scale_never_falls_below_the_floor():
    """A throttled network shrinks the seed scale, but only as far as the calibrated floor."""
    prob = _series(3, 5.0).compile()
    reference = float(prob.var_scale[0])
    assert throughput_bound(prob) < SHRINK_FLOOR * reference  # the areas would allow far less
    assert seed_mdot_scale(prob) == pytest.approx(SHRINK_FLOOR * reference, rel=1e-12)


def test_seed_scale_is_the_reference_where_no_area_limits_it():
    """A wide passage bounds nothing below the reference, so the seed is left as it was."""
    net = Network(gas=GAS, p_ref=P_OUT, T_ref=300.0)
    feed = net.add(cat.total_pressure_inlet(1.05 * P_OUT, 300.0))
    duct = net.add(cat.duct(0.1))
    out = net.add(cat.pressure_outlet(P_OUT))
    net.connect(feed, duct, 0.5)
    net.connect(duct, out, 0.5)
    prob = net.compile()
    assert seed_mdot_scale(prob) == pytest.approx(float(prob.var_scale[0]), rel=1e-12)


def test_seed_scale_is_left_alone_for_a_heat_release_flame():
    """A flame divides its power by the seeded flow, so that flow keeps the compiled reference."""
    net = Network(gas=GAS, p_ref=P_OUT, T_ref=300.0)
    feed = net.add(cat.total_pressure_inlet(2.0 * P_OUT, 300.0))
    flame = net.add(cat.heat_release_flame(1.0e5))
    out = net.add(cat.pressure_outlet(P_OUT))
    net.connect(feed, flame, 1e-3)
    net.connect(flame, out, 1e-3)
    prob = net.compile()
    assert throughput_bound(prob) < float(prob.var_scale[0])  # the areas would shrink it
    assert seed_mdot_scale(prob) == pytest.approx(float(prob.var_scale[0]), rel=1e-12)


@pytest.mark.parametrize("n_restrictions,pressure_ratio", [(2, 1.5), (2, 2.0), (3, 2.0), (4, 1.5)])
def test_series_restrictions_converge_from_the_default_seed(n_restrictions, pressure_ratio):
    """A seed sized from the median area starts these past what the orifices can pass."""
    prob = _series(n_restrictions, pressure_ratio).compile()
    res = _quiet(solve, prob)
    assert res.converged
    assert res.recovery == ""  # the sized seed reaches it directly, without a recovery
    est = states_table(prob, res.x)
    assert np.all(np.abs(est[ES_MDOT]) > 0.0)
    assert np.all(est[ES_P] > 0.0)


def _wild_starts(prob, n=12, seed=7):
    """Initial states with random flow directions, magnitudes and pressures, all admissible."""
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n):
        x0 = initial_guess(prob)
        x0[0, :] = rng.choice([-1.0, 1.0], prob.n_edges) * 10.0 ** rng.uniform(-1.0, 2.0, prob.n_edges)
        x0[1, :] = rng.uniform(0.5, 2.0, prob.n_edges) * P_OUT
        draws.append(x0)
    return draws


def test_wild_initial_states_are_recovered_onto_the_same_solution():
    """Random starts reach the solution the default seed does, and the raw attempts do not."""
    prob = _series(2, 2.0).compile()
    reference = _quiet(solve, prob)
    assert reference.converged
    expected = states_table(prob, reference.x)[ES_MDOT]

    raw_failures = 0
    for x0 in _wild_starts(prob):
        raw_failures += not _quiet(solve, prob, x0=x0.copy(), recover=False).converged
        res = _quiet(solve, prob, x0=x0.copy())
        assert res.converged
        assert states_table(prob, res.x)[ES_MDOT] == pytest.approx(expected, rel=1e-6)
    # the recoveries are what carries them: most of these starts stall on their own
    assert raw_failures > 0


def test_recover_false_reports_the_first_attempt():
    """The recoveries are opt-out, so a caller can still see the raw single attempt."""
    prob = _series(2, 2.0).compile()
    stalled = [x0 for x0 in _wild_starts(prob) if not _quiet(solve, prob, x0=x0.copy(), recover=False).converged]
    assert stalled, "expected at least one start the solver cannot walk back from"
    assert _quiet(solve, prob, x0=stalled[0].copy()).converged


def test_a_retry_keeps_the_reference_when_the_subsonic_check_is_off():
    """The guard holds at both call sites: the retries re-size on the same terms the seed does.

    The subsonic backstop re-solves with the check off, so a retry that re-sized regardless would
    let the shrunk scale back in on a caller who asked to see the branch a cold seed reaches.
    """
    prob = _series(3, 5.0).compile()
    reference = float(prob.var_scale[0])
    assert seed_mdot_scale(prob) < reference  # the network is throttled enough for it to matter
    x0 = initial_guess(prob)
    x0[0, :] = 100.0 * reference

    enforced = next(_recoveries(prob, x0, KAPPA_STAGES, True))[1]
    raw = next(_recoveries(prob, x0, KAPPA_STAGES, False))[1]
    assert np.allclose(enforced[0, :], SEED_MDOT_FRACTION * seed_mdot_scale(prob))
    assert np.allclose(raw[0, :], SEED_MDOT_FRACTION * reference)


def test_a_recovery_does_not_run_when_the_first_attempt_converges():
    """Nothing a recovery does can reach a state that has already converged."""
    prob = _series(1, 1.5).compile()
    res = _quiet(solve, prob)
    assert res.converged and res.recovery == ""
