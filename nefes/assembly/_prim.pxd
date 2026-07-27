# cython: language_level=3
#
# The compiled twin of _prim.py: the same elementary math, dispatched by the compiler
# instead of by numpy.  C has no generic sqrt, so the fused type picks `sqrt` or `csqrt`
# per specialization; both are inline, so a kernel that calls one pays a machine
# instruction rather than a call.
#
# This is a declaration-only header with inline bodies, cimported by the compiled kernel
# modules.  _prim.py is never compiled -- the two files together are the one place in the
# package where a routine is written once per backend, and they exist because the choice
# of C routine cannot be made at run time.

from libc.math cimport exp, log, sqrt

cdef extern from "complex.h" nogil:
    double complex csqrt(double complex z)
    double complex cexp(double complex z)
    double complex clog(double complex z)

ctypedef fused prim_t:
    double
    double complex


cdef inline prim_t ksqrt(prim_t z) noexcept nogil:
    """Square root of a real or complex argument, resolved at compile time."""
    if prim_t is double:
        return sqrt(z)
    else:
        return csqrt(z)


cdef inline double kreal(prim_t z) noexcept nogil:
    """Real part of a real or complex argument, resolved at compile time."""
    if prim_t is double:
        return z
    else:
        return z.real


cdef inline prim_t kexp(prim_t z) noexcept nogil:
    """Exponential of a real or complex argument, resolved at compile time."""
    if prim_t is double:
        return exp(z)
    else:
        return cexp(z)


cdef inline prim_t klog(prim_t z) noexcept nogil:
    """Natural logarithm of a real or complex argument, resolved at compile time."""
    if prim_t is double:
        return log(z)
    else:
        return clog(z)
