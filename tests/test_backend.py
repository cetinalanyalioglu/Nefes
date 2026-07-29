"""The kernel backends: selection, and that they are interchangeable.

One set of kernel sources runs under numba, under an ahead-of-time Cython build, or as
plain Python.  Which one is active is a *speed* decision only, so the contract these
tests hold is that the selection behaves predictably and that the plain-Python path --
the reference the compiled ones are checked against, and the one a browser build falls
back on -- produces the same answers as the compiled path in the same number of steps.

The cross-backend comparison runs the plain-Python path in a subprocess, since a backend
is resolved once when ``nefes`` is first imported and cannot be switched afterwards.
"""

import json
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from nefes import backend
from nefes._backend import _no_jit, available

# Networks solved on both backends and compared.  Kept small: the plain-Python path runs
# the same kernels interpreted, so a large reacting slate would dominate the suite.
_COMPARE_SCRIPT = """
import json, warnings
warnings.simplefilter("ignore")
import numpy as np
from nefes._backend import BACKEND
from nefes.chem.composition import equivalence_ratio_mixture
from nefes.elements import catalog as cat
from nefes.shell import Network
from nefes.thermo import SpeciesSet
from nefes.thermo.api import EQ_FROZEN, EQ_KERNEL
from nefes.thermo.configure import equilibrium

out = {"backend": BACKEND}

net = Network(p_ref=101325.0, T_ref=300.0, mdot_ref=0.1, h_ref=3e5)
net.add(cat.mass_flow_inlet(0.1, 300.0))
net.add(cat.duct(0.3))
net.add(cat.orifice(0.003))
net.add(cat.pressure_outlet(101325.0, Tt_backflow=300.0))
for i in range(3):
    net.connect(i, i + 1, 0.01)
s = net.solve()
out["pg_iters"] = int(s.result.iterations)
out["pg_state"] = np.asarray(s.result.x).ravel().tolist()

lib = SpeciesSet.from_cea(species=["H2", "O2", "N2", "H2O", "OH", "H", "O"])
mix = equivalence_ratio_mixture({"H2": 1.0}, {"O2": 0.21, "N2": 0.79}, 1.0, species_set=lib)
rnet = Network(equilibrium(lib), p_ref=101325.0, T_ref=300.0, mdot_ref=1.0, h_ref=1e6)
rnet.add(cat.mass_flow_inlet(1.0, 300.0, composition=mix, basis="mole"))
rnet.add(cat.equilibrium_flame())
rnet.add(cat.duct(0.3))
rnet.add(cat.pressure_outlet(101325.0, Tt_backflow=300.0, composition=mix, basis="mole"))
rnet.connect(0, 1, 0.05, edge_model=EQ_FROZEN)
rnet.connect(1, 2, 0.05, edge_model=EQ_KERNEL)
rnet.connect(2, 3, 0.05, edge_model=EQ_KERNEL)
r = rnet.solve()
out["rx_iters"] = int(r.result.iterations)
out["rx_state"] = np.asarray(r.result.x).ravel().tolist()
out["rx_T"] = r.field("T").tolist()
print("@@" + json.dumps(out))
"""


def _run_on(backend_name):
    """Solve the comparison networks in a subprocess pinned to ``backend_name``."""
    env = dict(os.environ, NEFES_BACKEND=backend_name)
    proc = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(_COMPARE_SCRIPT)],
        env=env,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    assert proc.returncode == 0, f"{backend_name} backend failed:\n{proc.stderr[-3000:]}"
    line = next(ln for ln in proc.stdout.splitlines() if ln.startswith("@@"))
    return json.loads(line[2:])


def test_backend_is_one_of_the_three():
    assert backend() in ("accel", "numba", "python")


def test_python_is_always_available():
    # it needs no compiler, so it is the backstop `auto` can always fall back to
    assert "python" in available()


def test_the_reported_backend_is_the_one_that_was_asked_for():
    assert _run_on("python")["backend"] == "python"


def test_an_uninstalled_backend_is_refused_not_downgraded():
    """Asking for a backend that is not built must fail loudly, not silently run slower."""
    env = dict(os.environ, NEFES_BACKEND="accel")
    proc = subprocess.run([sys.executable, "-c", "import nefes"], env=env, capture_output=True, text=True)
    if "accel" in available():
        pytest.skip("the compiled backend is built in this install")
    assert proc.returncode != 0
    assert "not installed" in proc.stderr


def test_an_unknown_backend_name_is_rejected():
    env = dict(os.environ, NEFES_BACKEND="turbo")
    proc = subprocess.run([sys.executable, "-c", "import nefes"], env=env, capture_output=True, text=True)
    assert proc.returncode != 0
    assert "NEFES_BACKEND" in proc.stderr


def test_the_no_jit_stand_in_accepts_both_decorator_forms():
    def f(x):
        return x + 1

    assert _no_jit(f) is f  # bare @njit
    assert _no_jit(cache=True)(f) is f  # @njit(cache=True)
    assert _no_jit("f8(f8)", cache=True)(f) is f  # a signature is ignored too


@pytest.mark.slow
def test_the_backends_agree_on_the_solution_and_the_iteration_count():
    """The plain-Python kernels reach the same state as the compiled ones, in the same steps.

    This is the contract that lets the backend be a speed decision: were it not to hold,
    a browser build (which has no numba) would silently be solving a different problem.
    """
    ref = _run_on(backend() if backend() != "python" else "python")
    alt = _run_on("python")

    assert alt["pg_iters"] == ref["pg_iters"]
    assert alt["rx_iters"] == ref["rx_iters"]
    for key in ("pg_state", "rx_state", "rx_T"):
        a, b = np.asarray(ref[key]), np.asarray(alt[key])
        assert np.allclose(a, b, rtol=1e-11, atol=1e-11), key


def test_a_real_state_stays_real_through_every_reacting_entry_point():
    """A real argument must never come back complex, on any backend.

    The kernels are generic over real and complex, and the compiled build chooses which
    form to run from the argument types.  Where a caller is not itself typed the choice can
    fall to the complex form, and the residual then carries an imaginary part that is
    physically meaningless -- and does not raise, because complex arithmetic goes on
    working.  These are the reacting entry points the network reaches, each on real input.
    """
    from nefes.thermo import SpeciesDatabase
    from nefes.thermo.edge_state import (
        eq_frozen_state,
        eq_frozen_state_ke,
        eq_kernel_state,
        eq_kernel_state_ke_warm,
        eq_kernel_state_warm,
        eq_marker_state,
        eq_marker_state_ke_warm,
        eq_marker_state_warm,
        pack_equilibrium,
    )

    lib = SpeciesDatabase.default().select(["CH4", "O2", "N2", "CO2", "H2O", "CO", "H2", "OH", "O", "H"])
    names = list(lib.species_names)
    stream_Y = np.zeros((2, lib.n_species))
    stream_Y[0, names.index("O2")] = 0.233
    stream_Y[0, names.index("N2")] = 0.767
    stream_Y[1, names.index("CH4")] = 1.0
    tf, ti = pack_equilibrium(lib, stream_Y)

    xi = np.array([0.945, 0.055])
    h, p, mdot, ht, area = -1.0e5, 101325.0, 1.0, -1.0e5, 0.01
    calls = (
        (eq_frozen_state, (tf, ti, xi, h, p)),
        (eq_kernel_state, (tf, ti, xi, h, p)),
        (eq_marker_state, (tf, ti, xi, 0.5, h, p)),
        (eq_kernel_state_warm, (tf, ti, xi, h, p, np.zeros(64))),
        (eq_marker_state_warm, (tf, ti, xi, 0.5, h, p, np.zeros(64))),
        (eq_frozen_state_ke, (tf, ti, xi, mdot, p, ht, area, np.zeros(64))),
        (eq_kernel_state_ke_warm, (tf, ti, xi, mdot, p, ht, area, np.zeros(64))),
        (eq_marker_state_ke_warm, (tf, ti, xi, 0.5, mdot, p, ht, area, np.zeros(64))),
    )
    for fn, args in calls:
        # A producer writes its state into space the caller owns, so the buffer is real
        # here and a complex form reached by mistake would refuse to write into it.
        st = np.zeros(8)
        fn(*args, st)
        for value in st:
            assert not np.iscomplexobj(np.asarray(value)), f"{fn.__name__} returned a complex state"


class TestDtypePrimitives:
    """The three primitives that let a shared body carry a dtype branch.

    ``kiscomplex`` is asked which of the two solves a kernel is on, ``kimag`` reads a
    complex-step seed off a value, and ``kcomplex`` builds one back.  A compiled build
    answers all three at compile time, which is what lets the routines calling them be
    given C types; an interpreted one answers at run time.  The two must agree, and the
    active backend is whichever this session resolved -- so these run against it.
    """

    def test_a_real_value_carries_no_imaginary_part(self):
        from nefes.assembly._prim import kimag, kiscomplex

        assert not kiscomplex(1.5)
        assert kimag(1.5) == 0.0

    def test_a_complex_value_is_reported_as_one_even_with_a_zero_seed(self):
        # The question is which solve this is, not whether the seed happens to be zero:
        # a complex-step column crosses as complex128 whichever entry holds the step.
        from nefes.assembly._prim import kimag, kiscomplex

        assert kiscomplex(complex(1.5, 0.0))
        assert kimag(complex(1.5, 0.0)) == 0.0
        assert kimag(complex(1.5, 2.5)) == 2.5

    def test_a_value_is_rebuilt_at_the_type_it_is_asked_for(self):
        from nefes.assembly._prim import kcomplex

        assert kcomplex(1.5, 2.5, 1.0j) == complex(1.5, 2.5)
        # The imaginary part is dropped where the caller is real, which is the case no
        # caller reaches with one worth keeping.
        assert kcomplex(1.5, 2.5, 1.0) == 1.5

    def test_the_step_survives_the_round_trip_it_is_carried_through(self):
        # What the splice does with them: read the seed off the input, put it back on the
        # output. A derivative is only exact if that loses nothing.
        from nefes.assembly._prim import kcomplex, kimag, kreal

        z = complex(2400.0, 1.0e-30)
        assert kcomplex(kreal(z), kimag(z), z) == z
