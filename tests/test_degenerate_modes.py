"""Degenerate eigenvalues: a rotationally symmetric network carries repeated modes.

A ring of identical cans, cross-linked into a closed loop, is symmetric under rotation by one
can.  Its acoustic modes therefore group into azimuthal families: the in-phase family is
simple, whereas every family with a nonzero azimuthal order is **doubly degenerate**, one
member per direction of travel around the ring.  Both members count towards the
argument-principle total, so the eigensolver must return both or its completeness certificate
cannot close.

The tests below pin the two halves of that requirement.  A three-can ring must resolve its
degenerate pair and certify, and the de-duplication that removes Beyn's numerical repeats must
still remove a genuine repeat -- one eigenvector re-found, rather than a second direction of a
degenerate eigenspace.
"""

import numpy as np
import pytest

from nefes.elements import catalog as cat
from nefes.elements import dynamic_source as ds
from nefes.perturbation.stability.eigenmodes import _dedup
from nefes.shell import Network

# One can: feed, cold duct, n-tau flame, hot duct, cross-talk manifold, exit duct and throat.
CAN_MDOT = 0.3
CAN_TT_IN = 600.0
CAN_QDOT = 3.0e5
CAN_AREA = 0.02
CROSS_AREA = 0.002
CROSS_RESISTANCE = 2.0e4
EXIT_THROAT = 6.0e-3
P_OUT = 5.0e5
FTF_N, FTF_TAU = 1.0, 3.0e-3


def _ring(n_cans):
    """A ring of ``n_cans`` identical reacting cans joined by resistive cross-talk tubes."""
    net = Network()
    manifolds = []
    for i in range(n_cans):
        n_in = net.add(cat.mass_flow_inlet(CAN_MDOT, CAN_TT_IN, name=f"inlet-{i}"))
        n_cold = net.add(cat.duct(0.30, name=f"cold-{i}"))
        n_flame = net.add(cat.heat_release_flame(CAN_QDOT, name=f"flame-{i}"))
        n_hot = net.add(cat.duct(0.50, name=f"hot-{i}"))
        n_cross = net.add(cat.junction(recovery=0.0, name=f"cross-{i}"))
        n_exit = net.add(cat.duct(0.20, name=f"exit-{i}"))
        n_throat = net.add(cat.orifice(EXIT_THROAT, name=f"throat-{i}"))
        n_out = net.add(cat.pressure_outlet(P_OUT, name=f"outlet-{i}"))

        net.connect(n_in, n_cold, CAN_AREA)
        e_cold = net.connect(n_cold, n_flame, CAN_AREA)
        net.connect(n_flame, n_hot, CAN_AREA)
        net.connect(n_hot, n_cross, CAN_AREA)
        net.connect(n_cross, n_exit, CAN_AREA)
        net.connect(n_exit, n_throat, CAN_AREA)
        net.connect(n_throat, n_out, CAN_AREA)

        net.set_dynamic_source(n_flame, ds.n_tau_flame(FTF_N, FTF_TAU, e_cold, quantity="u"))
        manifolds.append(n_cross)

    # The cross-talk ring needs a resistance that survives the zero mean cross-flow of the
    # symmetric state, hence a linear resistance rather than a quadratic loss.
    for i in range(n_cans):
        n_res = net.add(cat.linear_resistance(CROSS_RESISTANCE, name=f"xres-{i}"))
        n_duct = net.add(cat.duct(0.15, name=f"xduct-{i}"))
        net.connect(manifolds[i], n_res, CROSS_AREA)
        net.connect(n_res, n_duct, CROSS_AREA)
        net.connect(n_duct, manifolds[(i + 1) % n_cans], CROSS_AREA)
    return net


def test_symmetric_ring_resolves_its_degenerate_azimuthal_pair():
    """Three identical cans in a ring: one simple mode and one degenerate pair, certified."""
    sol = _ring(3).solve()
    assert sol.converged, sol.residual_norm

    modes = sol.eigenmodes(freq_band=(150.0, 300.0), growth_band=(-400.0, 400.0), isentropic=True)

    assert modes.certified
    assert len(modes.freqs) == 3

    freqs = np.sort(modes.freqs)
    # the pair shares one frequency and one growth rate; the in-phase mode sits apart
    assert freqs[1] == pytest.approx(freqs[2], rel=1e-6)
    assert freqs[0] != pytest.approx(freqs[1], rel=1e-3)

    # and the two members are independent directions, not one mode reported twice
    pair = modes.modes[np.argsort(modes.freqs)[1:]]
    pair = pair / np.linalg.norm(pair, axis=1, keepdims=True)
    overlap = abs(np.vdot(pair[0], pair[1]))
    assert overlap < 0.99


def test_dedup_keeps_independent_directions_and_drops_repeats():
    """The merge separates a degenerate partner from a re-found eigenvector."""
    rng = np.random.default_rng(0)
    v = rng.normal(size=8) + 1j * rng.normal(size=8)
    v /= np.linalg.norm(v)
    w = rng.normal(size=8) + 1j * rng.normal(size=8)
    w -= v * np.vdot(v, w)
    w /= np.linalg.norm(w)
    omega = 100.0 + 1j

    # the same eigenvector re-found, differing by a phase and by quadrature noise
    repeat = np.exp(1j * 0.7) * v + 1e-11 * rng.normal(size=8)
    kept = _dedup([omega, omega], [v, repeat], [1e-12, 1e-11])
    assert len(kept) == 1

    # a genuine partner: same eigenvalue, independent direction
    kept = _dedup([omega, omega], [v, w], [1e-12, 1e-12])
    assert len(kept) == 2
