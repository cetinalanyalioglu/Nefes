"""Frozen acoustic sound speed: the case-wide alternative to the equilibrium one.

A reacting edge recovers the **equilibrium** sound speed, in which the composition follows the
wave.  That is the low-frequency limit, and it is the right one at combustor frequencies; where
the chemical relaxation time is long against the acoustic period the composition does not move
and the **frozen** value applies instead.  ``equilibrium(acoustic_sound_speed="frozen")`` selects
it, case-wide, for the perturbation layer alone.

These pin: the default is unchanged, the option reaches only the acoustic table, the frozen value
exceeds the equilibrium one on a burnt edge, edges that already carry a fixed composition are
untouched, and the choice reaches the assembled operator.
"""

import os

import numpy as np
import pytest

from nefes.assembly.recover import ES_C, ES_CP, ES_DHDP, ES_DHDRHO, ES_M, ES_P, ES_RHO, ES_T, ES_U
from nefes.elements import catalog as cat
from nefes.shell.build import build_problem
from nefes.solver.control import auto_initial_guess, solve
from nefes.solver.report import states_table
from nefes.thermo.configure import equilibrium

MECH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "nefes", "thermo", "data", "h2o2.yaml")
AIR = {"O2": 0.21, "N2": 0.79}
AREA = 0.01
# node 0 inlet(air) | 1 duct | 2 H2 source | 3 duct | 4 flame | 5 duct | 6 outlet
BURNT_EDGES = (4, 5)  # downstream of the flame: marker = 1 at convergence
UNBURNT_EDGES = (0, 1, 2, 3)


def _air_datum():
    from nefes.thermo import SpeciesSet, Thermo

    lib = SpeciesSet.from_cantera(MECH)
    gas = Thermo(lib)
    idx = lib.species_index
    Y = np.zeros(lib.n_species)
    Y[idx["O2"]], Y[idx["N2"]] = 0.21, 0.79
    Y /= Y.sum()
    return gas, gas.enthalpy_mass(Y, 300.0)


def _solved(acoustic_sound_speed="equilibrium"):
    gas, h_air = _air_datum()
    els = [
        cat.total_pressure_inlet(1.2e5, 300.0, composition=AIR, basis="mole"),
        cat.duct(0.4),
        cat.mass_source(0.006, 300.0, composition={"H2": 1.0}, basis="mole"),
        cat.duct(0.4),
        cat.equilibrium_flame(),
        cat.duct(0.5),
        cat.mass_flow_outlet(0.406),
    ]
    edges = [(0, 1, AREA), (1, 2, AREA), (2, 3, AREA), (3, 4, AREA), (4, 5, AREA), (5, 6, AREA)]
    prob = build_problem(
        equilibrium(gas.mech, acoustic_sound_speed=acoustic_sound_speed),
        els,
        edges,
        mdot_ref=0.4,
        p_ref=1e5,
        h_ref=h_air,
    )
    res = solve(prob, auto_initial_guess(prob))
    assert res.converged
    return prob, np.ascontiguousarray(res.x)


# -- configuration ----------------------------------------------------------


def test_default_is_equilibrium():
    gas, _ = _air_datum()
    assert equilibrium(gas.mech).acoustic_sound_speed == "equilibrium"


def test_invalid_option_rejected():
    gas, _ = _air_datum()
    with pytest.raises(ValueError, match="acoustic_sound_speed"):
        equilibrium(gas.mech, acoustic_sound_speed="isentropic")


def test_option_survives_the_build_time_rebuild():
    """A deferred (automatic) species set is repacked at build; the choice must ride along."""
    gas, h_air = _air_datum()
    els = [
        cat.total_pressure_inlet(1.2e5, 300.0, composition=AIR, basis="mole"),
        cat.pressure_outlet(1.0e5, 300.0),
    ]
    prob = build_problem(
        equilibrium(acoustic_sound_speed="frozen"), els, [(0, 1, AREA)], mdot_ref=0.4, p_ref=1e5, h_ref=h_air
    )
    assert prob.gas.acoustic_sound_speed == "frozen"


# -- what the option touches ------------------------------------------------


def test_default_leaves_the_acoustic_table_identical():
    prob, x = _solved()  # equilibrium (the default)
    np.testing.assert_array_equal(states_table(prob, x, acoustic=True), states_table(prob, x, acoustic=False))


def test_frozen_leaves_the_mean_table_untouched():
    """The mean flow, the Mach number and the choking condition keep the equilibrium value."""
    prob_eq, x_eq = _solved("equilibrium")
    prob_fr, x_fr = _solved("frozen")
    np.testing.assert_allclose(x_fr, x_eq, rtol=1e-10)  # the option cannot move the mean solve
    np.testing.assert_allclose(
        states_table(prob_fr, x_fr, acoustic=False), states_table(prob_eq, x_eq, acoustic=False), rtol=1e-10
    )


def test_frozen_exceeds_equilibrium_on_a_burnt_edge():
    """Dissociation absorbs part of a compression, so letting it respond softens the gas."""
    prob, x = _solved("frozen")
    eq = states_table(prob, x, acoustic=False)
    fr = states_table(prob, x, acoustic=True)
    for e in BURNT_EDGES:
        assert eq[ES_T, e] > 1000.0, "expected a burnt edge"
        assert fr[ES_C, e] > eq[ES_C, e]
        # small at this flame temperature: the two part company only where dissociation is strong
        assert (fr[ES_C, e] - eq[ES_C, e]) / eq[ES_C, e] < 0.01


def test_frozen_leaves_fixed_composition_edges_alone():
    """A perfect gas, an EQ_FROZEN edge and the unburnt leg already carry a frozen value."""
    prob, x = _solved("frozen")
    eq = states_table(prob, x, acoustic=False)
    fr = states_table(prob, x, acoustic=True)
    for e in UNBURNT_EDGES:
        assert fr[ES_C, e] == eq[ES_C, e]


def test_frozen_slots_stay_mutually_consistent():
    """``cp``, the caloric partials and the Mach number are re-derived from the new ``c``."""
    prob, x = _solved("frozen")
    fr = states_table(prob, x, acoustic=True)
    for e in BURNT_EDGES:
        c, rho, T, p, u = fr[ES_C, e], fr[ES_RHO, e], fr[ES_T, e], fr[ES_P, e], fr[ES_U, e]
        gamma = c * c * rho / p  # the local isentropic exponent recover_edge forms
        cp = c * c / (T * (gamma - 1.0))
        assert fr[ES_CP, e] == pytest.approx(cp, rel=1e-12)
        assert fr[ES_DHDRHO, e] == pytest.approx(-cp * T / rho, rel=1e-12)
        assert fr[ES_DHDP, e] == pytest.approx(cp * T / p, rel=1e-12)
        assert fr[ES_M, e] == pytest.approx(u / c, rel=1e-12)


# -- the case exchange ------------------------------------------------------


def _reacting_network(acoustic_sound_speed):
    """A reacting network on the *automatic* product slate, which the case writer and the

    reader both resolve against the packaged CEA database, so the document round-trips.
    """
    from nefes.shell import Network

    net = Network(
        equilibrium(acoustic_sound_speed=acoustic_sound_speed),
        p_ref=1e5,
        T_ref=300.0,
        mdot_ref=0.4,
    )
    net.add(cat.total_pressure_inlet(1.2e5, 300.0, composition=AIR, basis="mole", name="inlet"))
    net.add(cat.duct(0.4, name="feed"))
    net.add(cat.pressure_outlet(1.0e5, 300.0, name="back"))
    net.connect(0, 1, AREA, name="a")
    net.connect(1, 2, AREA, name="b")
    return net


@pytest.mark.parametrize("choice", ["equilibrium", "frozen"])
def test_case_file_round_trip(choice):
    from nefes.io import case_from_dict, case_to_dict

    doc = case_to_dict(_reacting_network(choice))
    written = (doc["model"]["globalAttributes"] or {}).get("acousticSoundSpeed")
    # the default stays out of the document, so an untouched case round-trips unchanged
    assert written == (None if choice == "equilibrium" else "frozen")
    assert case_from_dict(doc).gas.acoustic_sound_speed == choice


def test_case_file_rejects_an_unknown_value():
    from nefes.io import case_from_dict, case_to_dict

    doc = case_to_dict(_reacting_network("frozen"))
    doc["model"]["globalAttributes"]["acousticSoundSpeed"] = "isothermal"
    with pytest.raises(ValueError, match="acousticSoundSpeed"):
        case_from_dict(doc)


# -- the choice reaches the operator ----------------------------------------


def test_operator_sees_the_choice():
    from nefes.perturbation.operator.operator import assemble_acoustic, build_acoustic_blocks

    omega = 2.0 * np.pi * 250.0
    prob_eq, x_eq = _solved("equilibrium")
    prob_fr, x_fr = _solved("frozen")
    D_eq = assemble_acoustic(omega, build_acoustic_blocks(prob_eq, x_eq))
    D_fr = assemble_acoustic(omega, build_acoustic_blocks(prob_fr, x_fr))
    a_eq = D_eq.toarray() if hasattr(D_eq, "toarray") else np.asarray(D_eq)
    a_fr = D_fr.toarray() if hasattr(D_fr, "toarray") else np.asarray(D_fr)
    assert a_eq.shape == a_fr.shape
    assert not np.allclose(a_eq, a_fr), "the frozen choice never reached the assembled operator"
