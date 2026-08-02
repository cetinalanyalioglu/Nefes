"""The continuation schedule: independent width rungs, a skipped rung, and the width on the state."""

import warnings

import numpy as np
import pytest

import nefes
from nefes.assembly.recover import ES_HT, ES_MDOT, ES_U
from nefes.elements import catalog as cat
from nefes.shell.network import Network
from nefes.solver import control, solve
from nefes.solver.control import KAPPA_STAGES, _rungs
from nefes.solver.report import residual_breakdown, states_table
from nefes.thermo.configure import equilibrium, perfect_gas

R_AIR, GAMMA = 287.0, 1.4
P_OUT = 101325.0
GAS = perfect_gas(R_AIR, GAMMA)
CH4_AIR = {"CH4": 1.0, "O2": 2.0, "N2": 7.52}


def _quiet(fn, *args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kw)


def _grid(nx=5, ny=4):
    """A meshed distribution grid: many loops, every branch direction an output."""
    net = Network(gas=GAS, p_ref=P_OUT, T_ref=300.0)
    d = np.sqrt(4 * 5e-3 / np.pi)
    node = {(i, j): net.add(cat.junction(name=f"j{i}_{j}")) for i in range(nx) for j in range(ny)}
    feed = net.add(cat.total_pressure_inlet(1.6 * P_OUT, 300.0, name="feed"))
    net.connect(feed, node[(0, 0)], 5e-3)
    for i in range(nx):
        for j in range(ny):
            if i + 1 < nx:
                p = net.add(cat.pipe(12.0, d, 0.02, name=f"h{i}_{j}"))
                net.connect(node[(i, j)], p, 5e-3)
                net.connect(p, node[(i + 1, j)], 5e-3)
            if j + 1 < ny:
                p = net.add(cat.pipe(12.0, d, 0.02, name=f"v{i}_{j}"))
                net.connect(node[(i, j)], p, 5e-3)
                net.connect(p, node[(i, j + 1)], 5e-3)
    net.connect(node[(nx - 1, ny - 1)], net.add(cat.pressure_outlet(P_OUT, name="dump")), 5e-3)
    return net


def _nozzle():
    net = Network(GAS, p_ref=P_OUT, T_ref=300.0)
    net.add(cat.total_pressure_inlet(1.3 * P_OUT, 300.0))
    net.add(cat.isentropic_area_change())
    net.add(cat.pressure_outlet(P_OUT, Tt_backflow=300.0))
    net.connect(0, 1, 0.10)
    net.connect(1, 2, 0.05)
    return net


def test_rungs_reads_both_schedule_forms():
    """A number is an artificial-resistance coefficient; a pair sets the width independently."""
    assert _rungs((0.1, 0.01, 0.0)) == ((0.1, None), (0.01, None), (0.0, None))
    assert _rungs(((0.1, 3e-2), (0.0, 1e-8))) == ((0.1, 3e-2), (0.0, 1e-8))


def test_the_default_schedule_sharpens_and_carries_no_artificial_resistance():
    """Every rung sets its own width, leaves the resistance at zero, and is sharper than the last."""
    rungs = _rungs(KAPPA_STAGES)
    assert all(kappa == 0.0 and eps is not None for kappa, eps in rungs)
    widths = [eps for _kappa, eps in rungs]
    assert widths == sorted(widths, reverse=True)


def test_the_state_carries_the_width_it_converged_at():
    """A residual read off the solution uses that width, so it agrees with the reported norm."""
    sol = _quiet(_nozzle().solve)
    mdot_ref = float(sol.problem.var_scale[0])
    assert sol.eps == pytest.approx(KAPPA_STAGES[-1][1] * mdot_ref, rel=1e-12)
    _labels, _R, R_hat = residual_breakdown(sol.problem, sol.x, eps=sol.eps)
    assert np.linalg.norm(R_hat) == pytest.approx(sol.residual_norm, rel=1e-6, abs=1e-14)


def test_a_width_rung_is_honoured():
    """A schedule of one pair converges at that width and reports it."""
    sol = _quiet(_nozzle().solve, kappa_stages=((0.0, 1e-3),))
    assert sol.converged
    assert sol.eps == pytest.approx(1e-3 * float(sol.problem.var_scale[0]), rel=1e-12)


def _spread(a, b):
    x, y = states_table(a.problem, a.x)[ES_MDOT], states_table(b.problem, b.x)[ES_MDOT]
    big = np.abs(y) > 1e-6 * np.max(np.abs(y))
    return float(np.max(np.abs(x - y)[big] / np.abs(y)[big]))


def test_sharpening_the_width_removes_its_imprint():
    """The width perturbs the converged answer at second order, and the ladder takes it to zero."""
    net = _grid()
    coarse = _quiet(net.solve, kappa_stages=((0.0, 3e-3),))
    floor = _quiet(net.solve, kappa_stages=((0.0, 3e-3), (0.0, 1e-4)))
    sharp = _quiet(net.solve, kappa_stages=((0.0, 3e-3), (0.0, 1e-4), (0.0, 1e-8)))
    assert coarse.converged and floor.converged and sharp.converged
    # a thirtyfold sharpening moves the answer far more than the rung below it does
    assert _spread(coarse, sharp) > 30.0 * _spread(floor, sharp)
    # the default schedule ends two rungs below the floor, so it agrees with the sharpest
    assert _spread(_quiet(net.solve), sharp) < 1e-9


def test_the_merit_refuses_a_state_at_the_vacuum_limit():
    """A state that has spent its total enthalpy on kinetic energy is not one to step onto.

    The steady residual has a descent path into that limit from some starts, along which the merit
    falls the whole way, so the line search only turns back if the region itself is refused.
    """
    net = _nozzle()
    sol = _quiet(net.solve)
    prob, res_scale = sol.problem, sol.problem.res_scale
    eps = sol.eps

    good, _R = control._merit(prob, sol.x, eps, 0.0, res_scale)
    assert np.isfinite(good)

    # the same state carrying far more flow: the static enthalpy is then a sliver of the total
    runaway = sol.x.copy()
    runaway[0, :] *= 1e4  # Mach 120, and the recovery still returns a state
    est = states_table(prob, runaway)
    fraction = float(np.min((est[ES_HT].real - 0.5 * est[ES_U].real ** 2) / est[ES_HT].real))
    assert fraction < control.MIN_STATIC_ENTHALPY_FRACTION
    assert not np.isfinite(control._merit(prob, runaway, eps, 0.0, res_scale)[0])


def test_the_merit_refuses_a_reacting_state_past_the_subsonic_scope():
    """A reacting network is held off the same descent path, by its closure rather than by the floor.

    The floor above reads the static enthalpy as a fraction of the total, which measures nothing
    when the total is formation-inclusive, so it is scoped to the perfect gas.  What guards a
    reacting network instead is that its equilibrium closure stops returning a state a few Mach
    numbers past the subsonic scope, far below the limit the floor cuts at.  The merit is infinite
    either way, and that is the property the solver rests on: were the closure to hand back a
    non-converged state rather than fail, the descent path would open up here too.
    """
    net = nefes.Network(
        equilibrium(),
        nodes=[
            cat.mass_flow_inlet(0.1, 300.0, composition=CH4_AIR, name="feed"),
            cat.equilibrium_flame(name="flame"),
            cat.pressure_outlet(1.0e5, 300.0, name="out"),
        ],
        edges=[(0, 1, 0.01), (1, 2, 0.01)],
    )
    sol = _quiet(net.solve)
    prob, res_scale, eps = sol.problem, sol.problem.res_scale, sol.eps
    assert np.isfinite(control._merit(prob, sol.x, eps, 0.0, res_scale)[0])

    # the fraction the perfect-gas floor tests rises above one here, so it could never fire:
    # the total is negative for this feed, and taking the kinetic part out makes it larger
    est = states_table(prob, sol.x)
    fraction = float(np.min((est[ES_HT].real - 0.5 * est[ES_U].real ** 2) / est[ES_HT].real))
    assert fraction > control.MIN_STATIC_ENTHALPY_FRACTION

    runaway = sol.x.copy()
    runaway[0, :] *= 100.0
    assert not np.isfinite(control._merit(prob, runaway, eps, 0.0, res_scale)[0])


def test_a_state_from_another_network_is_refused():
    """A stale warm start is named rather than solved from, which would run long and reach nothing."""
    small = _quiet(_nozzle().solve)
    bigger = _grid().compile()
    with pytest.raises(ValueError, match="different network"):
        _quiet(solve, bigger, x0=small.x)


def test_a_reverse_wired_chain_converges_under_the_default_schedule():
    """Every edge runs against its orientation, so the solve must find the direction itself."""
    nodes = [
        cat.pressure_outlet(0.8 * P_OUT, 300.0),
        cat.pipe(4.0, 0.08, 0.02),
        cat.total_pressure_inlet(1.4 * P_OUT, 300.0),
    ]
    net = nefes.Network(GAS, nodes, [(0, 1, 5e-3), (1, 2, 5e-3)], p_ref=P_OUT, T_ref=300.0)
    sol = _quiet(net.solve)
    assert sol.converged
    assert np.all(sol.field("mdot") < 0.0)  # the flow runs head to tail on every edge
    assert np.abs(sol.field("M")).max() < 1.0


def test_a_branch_that_reverses_needs_the_wide_opening_rung():
    """The opening rung is what lets a reversing branch find its direction.

    One feed splits to two outlets at different pressures, the higher of which draws flow back into
    the junction.  Started at a sharp width the solve does not find that direction; the default
    schedule opens wide enough to, and the rungs below sharpen the answer afterwards.
    """
    nodes = [
        cat.mass_flow_inlet(4.0, 300.0),
        cat.junction(recovery=0.0),
        cat.pressure_outlet(1.0e5, Tt_backflow=300.0),
        cat.pressure_outlet(1.25e5, Tt_backflow=300.0),
    ]
    edges = [(0, 1, 0.05), (1, 2, 0.03), (1, 3, 0.03)]
    net = nefes.Network(GAS, nodes, edges, p_ref=1.0e5, T_ref=300.0, mdot_ref=4.0)
    sol = _quiet(net.solve)
    assert sol.converged
    mdot = sol.field("mdot")
    assert mdot[2] < 0.0  # the high-pressure outlet feeds back into the junction
    assert abs(mdot[0] - mdot[1] - mdot[2]) < 1e-6 * (abs(mdot).max() + 1.0)
    # recover=False isolates the schedule: the retries would otherwise rescue this from a new start
    sharp = _quiet(net.solve, kappa_stages=((0.0, 1e-4),), recover=False)
    assert not sharp.converged  # without the wide opening rung the direction is not found
