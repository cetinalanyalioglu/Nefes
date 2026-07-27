"""Smooth (C-infinity), complex-step-safe replacements for non-smooth functions.

Every function here is analytic in a neighbourhood of the real axis, so the
complex-step derivative trick (``x + 1j*h``) propagates exact derivatives
through them.  NEVER use ``abs``, ``sign``, ``min``, ``max`` or branch on a
solution variable inside a residual definition, use these instead.

The regularization scale ``delta`` is chosen relative to a problem reference
value (e.g. ``1e-3 * mdot_ref``).  The error introduced at a converged state
with ``|x| >> delta`` is ``O(delta^2 / x^2)`` -- quadratically small.

Every function is dtype-generic: one source yields a real specialization (which
evaluates the residual) and a ``complex128`` one (which carries the complex-step
seed).  ``delta`` is generic too, because a junction sets its smoothing scale from
a port total pressure, which is itself part of the flow state.  The square roots
are analytic in both because every radicand here is strictly positive on the real
axis (the ``+ delta^2`` / ``+ eps^2`` floor guarantees it), so the complex branch
never approaches the cut on ``(-inf, 0]``.

The ``cython`` annotations are how the ahead-of-time build types this module; they
are inert on the numba and plain-Python backends (see :mod:`nefes._backend`).
"""

import cython

if cython.compiled:  # the build takes the C primitives; nothing else can
    from cython.cimports.nefes.assembly._prim import ksqrt
else:
    from ._prim import ksqrt

from .._backend import jit_kernels

# Real or complex, resolved per specialization by the compiler and by numba alike.
real_t = cython.fused_type(cython.double, cython.doublecomplex)


@cython.ccall
@cython.exceptval(check=False)
def smooth_abs(x: real_t, delta: real_t) -> real_t:
    """``|x|`` regularized as ``sqrt(x^2 + delta^2)`` (delta is NOT subtracted).

    ``smooth_abs(0) = delta``; for ``|x| >> delta`` it tends to
    ``|x| + delta^2/(2|x|)``.
    """
    return ksqrt(x * x + delta * delta)


@cython.ccall
@cython.exceptval(check=False)
@cython.locals(d=real_t)
def smooth_min(a: real_t, b: real_t, delta: real_t) -> real_t:
    """``min(a, b)`` regularized as ``0.5 * (a + b - sqrt((a - b)^2 + delta^2))``.

    ``smooth_min(a, a) = a - delta/2``; the smoothed value never exceeds the true
    minimum (it under-estimates by ``delta^2 / (4|a - b|)`` when the two are well
    separated, ``delta/2`` when they are equal), so a feasibility ceiling built from it
    stays on the safe side.  Analytic on the real axis (the ``+ delta^2`` floor keeps the
    radicand positive), so the complex-step derivative is exact.
    """
    d = a - b
    return 0.5 * (a + b - ksqrt(d * d + delta * delta))


@cython.ccall
@cython.exceptval(check=False)
def smooth_pos(x: real_t, delta: real_t) -> real_t:
    """``max(x, 0)`` regularized: ``0.5 * (x + sqrt(x^2 + delta^2))``.

    ``smooth_pos(0) = delta/2``; ``-> x`` for ``x >> delta``;
    ``-> delta^2/(4|x|)`` for ``x << -delta``.
    """
    return 0.5 * (x + ksqrt(x * x + delta * delta))


@cython.ccall
@cython.exceptval(check=False)
def smooth_step(x: real_t, delta: real_t) -> real_t:
    """Heaviside step regularized: ``0.5 * (1 + x / sqrt(x^2 + delta^2))``.

    ``smooth_step(0) = 1/2``; ``-> 1`` for ``x >> delta``; ``-> 0`` for
    ``x << -delta``.  This is the smooth upwind weight used in the edge
    enthalpy-transport equation.
    """
    return 0.5 * (1.0 + x / ksqrt(x * x + delta * delta))


@cython.ccall
@cython.exceptval(check=False)
@cython.locals(s_lo=real_t, s_hi=real_t)
def marker_gate(x: real_t, delta: real_t) -> real_t:
    """Burnt-marker blend weight: a smooth gate with ``g(0) = 0`` and ``g(1) = 1`` exactly.

    The reacting closure blends the frozen (unburnt) and equilibrium (burnt) states by
    ``g = marker_gate(b)`` of the transported burnt marker ``b`` (theory: the marker is
    bimodal at convergence, ``b in {0, 1}``).  Built by re-centering and **normalizing** the
    smooth step about ``b = 1/2``::

        g(b) = (S(b - 1/2) - S(-1/2)) / (S(1/2) - S(-1/2)),   S(.) = smooth_step(., delta)

    so ``g(0) = 0`` and ``g(1) = 1`` to machine precision (the normalization removes the
    rational step's tail leak) -- a frozen edge is *pure* frozen and a burnt edge *pure*
    equilibrium, with the blend active only in transients.  Monotone and bounded for every
    real ``b`` (no overflow, no overshoot blow-up outside ``[0, 1]``), and complex-step-safe
    (only ``smooth_step`` primitives).  ``delta`` sets the transition width; the zero-leak
    normalization makes the converged accuracy independent of it, so it can stay gentle
    (Newton-friendly).  ``dg/db`` is small at ``b in {0, 1}``, so the marker is nearly
    decoupled from the acoustics at the converged state.
    """
    # The two reference levels are taken at the same dtype as ``delta`` so a complex
    # smoothing scale (a junction sets one from a port total pressure) stays exact.
    s_lo = smooth_step(delta * 0.0 - 0.5, delta)
    s_hi = smooth_step(delta * 0.0 + 0.5, delta)
    return (smooth_step(x - 0.5, delta) - s_lo) / (s_hi - s_lo)


@cython.ccall
@cython.exceptval(check=False)
def smooth_sign_sq(x: real_t, delta: real_t) -> real_t:
    """``x * |x|`` regularized as ``x * sqrt(x^2 + delta^2)`` (smooth at 0).

    The direction-aware dynamic-pressure term used by loss elements: a loss
    proportional to ``x * |x|`` opposes the flow in both directions (second
    law) and stays differentiable through ``x = 0``.
    """
    return x * ksqrt(x * x + delta * delta)


@cython.ccall
@cython.exceptval(check=False)
def fischer_burmeister(a: real_t, b: real_t, eps: real_t) -> real_t:
    """Smoothed Fischer-Burmeister complementarity residual.

    The exact function ``phi(a, b) = a + b - sqrt(a^2 + b^2)`` vanishes iff
    ``a >= 0``, ``b >= 0`` and ``a*b = 0`` -- it encodes an either/or regime
    switch as a SINGLE residual with no branching.  The ``eps``-smoothing
    rounds the corner: on the smoothed root manifold ``2*a*b = eps^2``, so
    within a regime the "off" variable is pinned to ``eps^2/(2*active)`` -- a
    quadratically small bias, same philosophy as the other regularizations.

    Used for emergent regime switches: choking (subsonic-and-lossless vs
    sonic-and-lossy) in area changes and pressure outlets.
    """
    return a + b - ksqrt(a * a + b * b + eps * eps)


# Applied here rather than at each def: on the numba backend this rebinds every name
# above to its compiled dispatcher, and on the other two it does nothing.
jit_kernels(
    __name__,
    (
        "smooth_abs",
        "smooth_min",
        "smooth_pos",
        "smooth_step",
        "marker_gate",
        "smooth_sign_sq",
        "fischer_burmeister",
    ),
)
