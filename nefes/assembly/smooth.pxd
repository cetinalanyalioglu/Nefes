# cython: language_level=3
#
# Types for smooth.py, read only by the ahead-of-time build.  The bodies stay plain
# Python and are shared with the numba and interpreted backends; everything that makes
# them C lives here, which is why nothing in this file has a body.
#
# Every kernel is generic over `prim_t`, so the compiler emits a real specialization
# (which evaluates the residual) and a complex128 one (which carries the complex-step
# seed) from one source, exactly as numba does.  `delta` is generic too: a junction sets
# its smoothing scale from a port total pressure, so the scale is itself part of the
# flow state and must carry the seed with it.
#
# `noexcept nogil` is what keeps a call to one of these a machine instruction rather than
# a trip through Python's error state; none of them can raise, since every radicand is
# floored strictly positive by construction.
#
# Cython checks these against the bodies at build time, so a signature that drifts from
# its source is a build error rather than a silent mismatch.

cimport cython

from nefes.assembly._prim cimport ksqrt, prim_t

cpdef prim_t smooth_abs(prim_t x, prim_t delta) noexcept nogil

@cython.locals(d=prim_t)
cpdef prim_t smooth_min(prim_t a, prim_t b, prim_t delta) noexcept nogil

cpdef prim_t smooth_pos(prim_t x, prim_t delta) noexcept nogil

cpdef prim_t smooth_step(prim_t x, prim_t delta) noexcept nogil

@cython.locals(s_lo=prim_t, s_hi=prim_t)
cpdef prim_t marker_gate(prim_t x, prim_t delta) noexcept nogil

cpdef prim_t smooth_sign_sq(prim_t x, prim_t delta) noexcept nogil

cpdef prim_t fischer_burmeister(prim_t a, prim_t b, prim_t eps) noexcept nogil
