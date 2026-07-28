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

from cython.view cimport array as cvarray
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


cdef inline prim_t[::1] kzeros(Py_ssize_t n, prim_t z):
    """A zeroed buffer of length ``n`` at ``z``'s type, allocated without going through numpy.

    The dtype cannot be chosen at run time in C, so the specialization chooses it; and the
    buffer comes from the allocator directly, which is markedly cheaper than an array.
    """
    cdef prim_t[::1] out
    cdef Py_ssize_t i
    if prim_t is double:
        out = cvarray(shape=(n,), itemsize=sizeof(double), format="d", mode="c")
    else:
        out = cvarray(shape=(n,), itemsize=sizeof(double complex), format="Zd", mode="c")
    for i in range(n):
        out[i] = 0.0
    return out


cdef inline prim_t[:, ::1] kview2(prim_t[::1] a, Py_ssize_t o, Py_ssize_t n0, Py_ssize_t n1):
    """A two-dimensional view of a block of ``a``, built from its address.

    A typed buffer cannot be reshaped, so the block is read back at the wanted shape from
    where it starts.  No memory moves and nothing is allocated but the view itself.
    """
    return <prim_t[:n0, :n1]> &a[o]


cdef inline prim_t[:, :, ::1] kview3(prim_t[::1] a, Py_ssize_t o, Py_ssize_t n0,
                                     Py_ssize_t n1, Py_ssize_t n2):
    """A three-dimensional view of a block of ``a``, built from its address."""
    return <prim_t[:n0, :n1, :n2]> &a[o]
