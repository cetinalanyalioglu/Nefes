"""The in-kernel dense solve: same answer as the library, and exact under a complex step.

:mod:`nefes.assembly.dense` replaces the library solve inside the equilibrium kernels, so
it owes two things.  It must agree with the library on the systems those kernels build,
real and complex alike, and it must carry a complex-step seed exactly -- which is the
reason its pivot is located on the real part rather than the full magnitude.
"""

import numpy as np
import pytest

from nefes.assembly.dense import lu_factor, lu_solve, lu_solve_copy

CS_H = 1e-30  # complex-step perturbation, as the assembly uses


def _solve(A, b):
    """Solve through the kernel routines, leaving the inputs untouched."""
    n = A.shape[0]
    x = np.zeros(n, dtype=A.dtype)
    ok = lu_solve_copy(A, b, np.zeros_like(A), np.zeros(n, dtype=np.int64), x)
    assert ok
    return x


@pytest.mark.parametrize("n", [1, 2, 3, 4, 6, 9, 15])
def test_matches_the_library_on_random_systems(n):
    """Plain random matrices -- deliberately *not* diagonally dominant.

    A dominant diagonal never pivots, so it exercises none of the row interchanges and
    none of the permutation bookkeeping that goes with them.
    """
    rng = np.random.default_rng(1234 + n)
    for _ in range(20):
        A = rng.normal(size=(n, n))
        b = rng.normal(size=n)
        if abs(np.linalg.cond(A)) > 1e10:
            continue  # an accidentally near-singular draw says nothing about either solver
        assert _solve(A, b) == pytest.approx(np.linalg.solve(A, b), rel=1e-8, abs=1e-10)


@pytest.mark.parametrize("n", [3, 6, 11])
def test_random_systems_actually_exercise_pivoting(n):
    """Guard the guard: the random draws above must really provoke row interchanges."""
    rng = np.random.default_rng(1234 + n)
    swaps = 0
    for _ in range(20):
        piv = np.zeros(n, dtype=np.int64)
        assert lu_factor(rng.normal(size=(n, n)), piv)
        swaps += int(np.sum(piv != np.arange(n)))
    assert swaps > 0


@pytest.mark.parametrize("n", [2, 5, 8])
def test_matches_the_library_on_complex_systems(n):
    rng = np.random.default_rng(77 + n)
    A = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    b = rng.normal(size=n) + 1j * rng.normal(size=n)
    assert _solve(A, b) == pytest.approx(np.linalg.solve(A, b), rel=1e-8, abs=1e-10)


def test_reduced_equilibrium_system():
    """A reduced matrix taken from the HP equilibrium kernel, decoupled row and all.

    The compaction leaves an identity row and column for an element with no products (here
    the fourth), and the remainder pivots; this is the shape the kernel actually solves.
    """
    A = np.array(
        [
            [43.4729752, 13.0418926, 0.0, 0.0, 26.0837851, 37.7346035],
            [13.0418926, 34.7783802, 4.34729752, 0.0, 26.0837851, 123.337278],
            [0.0, 4.34729752, 21.7364876, 0.0, 13.0418926, 67.3126843],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [26.0837851, 26.0837851, 13.0418926, 0.0, 0.0, 197.953662],
            [37.7346035, 123.337278, 67.3126843, 0.0, 197.953662, 3017.32711],
        ]
    )
    b = np.array([-678.53734649, -719.52571258, -317.16652282, 0.0, -814.61970867, -2364.81090207])
    x = _solve(A, b)
    assert x == pytest.approx(np.linalg.solve(A, b), rel=1e-8, abs=1e-10)
    assert np.max(np.abs(A @ x - b)) < 1e-9  # and it really solves the system


def test_pivoting_handles_a_zero_leading_entry():
    """A zero pivot must be swapped away, not divided by."""
    A = np.array([[0.0, 2.0], [3.0, 1.0]])
    b = np.array([4.0, 5.0])
    assert _solve(A, b) == pytest.approx(np.linalg.solve(A, b), rel=1e-12)


def test_singular_matrix_is_reported_not_raised():
    A = np.array([[1.0, 2.0], [2.0, 4.0]])  # rank 1
    x = np.zeros(2)
    ok = lu_solve_copy(A, np.array([1.0, 2.0]), np.zeros((2, 2)), np.zeros(2, dtype=np.int64), x)
    assert ok is False


def test_one_factorization_serves_several_right_hand_sides():
    rng = np.random.default_rng(9)
    n = 6
    A = rng.normal(size=(n, n))
    B = [rng.normal(size=n) for _ in range(3)]

    work = A.copy()
    piv = np.zeros(n, dtype=np.int64)
    assert lu_factor(work, piv)
    for b in B:
        x = np.zeros(n)
        lu_solve(work, piv, b.copy(), x)
        assert x == pytest.approx(np.linalg.solve(A, b), rel=1e-10, abs=1e-12)


def test_complex_step_through_the_solve_is_exact():
    """d/dp of ``x = A(p)^-1 b(p)`` by complex step matches the analytic sensitivity.

    The system is the shape the equilibrium kernels solve: both the matrix and the
    right-hand side depend on the seeded parameter, so the derivative has to travel
    through the factorization, not merely the back substitution.
    """
    rng = np.random.default_rng(3)
    n = 5
    A0 = rng.normal(size=(n, n)) + 0.5 * n * np.eye(n)
    dA = rng.normal(size=(n, n))
    b0 = rng.normal(size=n)
    db = rng.normal(size=n)
    p = 0.7

    def system(pv):
        return A0 + pv * dA, b0 + pv * db

    A, b = system(p)
    x = np.linalg.solve(A, b)
    # analytic: A x' = b' - A' x
    dx_exact = np.linalg.solve(A, db - dA @ x)

    Ac, bc = system(complex(p, CS_H))
    xc = _solve(np.ascontiguousarray(Ac), np.ascontiguousarray(bc))
    dx_cs = xc.imag / CS_H

    assert dx_cs == pytest.approx(dx_exact, rel=1e-9, abs=1e-11)


def test_the_pivot_sequence_ignores_the_imaginary_seed():
    """Two rows near-equal in real magnitude must pivot the same way seeded or not.

    Were the pivot located on the full magnitude, the seed could reorder such a pair and
    the derivative would jump; locating it on the real part removes that possibility.
    """
    n = 3
    A = np.array([[1.0, 0.5, 0.25], [1.0, 2.0, 0.5], [0.3, 0.4, 3.0]])
    b = np.array([1.0, 2.0, 3.0])

    piv_real = np.zeros(n, dtype=np.int64)
    assert lu_factor(A.copy(), piv_real)

    # seed the entry that would tip the first-column pivot comparison
    Ac = A.astype(np.complex128)
    Ac[1, 0] += 1j * CS_H
    piv_cs = np.zeros(n, dtype=np.int64)
    assert lu_factor(Ac.copy(), piv_cs)

    assert np.array_equal(piv_real, piv_cs)
    assert _solve(Ac, b.astype(np.complex128)).real == pytest.approx(np.linalg.solve(A, b), rel=1e-12)
