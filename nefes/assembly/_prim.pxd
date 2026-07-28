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


cdef inline double kimag(prim_t z) noexcept nogil:
    """Imaginary part of a real or complex argument, resolved at compile time.

    Zero for a real argument, as ``float.imag`` is in Python, so a caller reading a seed
    off a value need not first ask which it has.
    """
    if prim_t is double:
        return 0.0
    else:
        return z.imag


cdef inline bint kiscomplex(prim_t z) noexcept nogil:
    """Whether ``z`` carries an imaginary part at all, resolved at compile time.

    Not whether that part is non-zero: a complex-step column crosses as complex128 even
    where the seed sits elsewhere, and the question every caller is really asking is
    which of the two solves it is on.  Compiled this is a constant and the branch it
    guards is dropped, which is the whole reason it exists -- a kernel that asked the
    same question of a Python object could not be given C types at all.
    """
    if prim_t is double:
        return False
    else:
        return True


cdef inline prim_t kcomplex(double re, double im, prim_t z) noexcept nogil:
    """A value of ``z``'s type from a real and an imaginary part; ``z``'s value is unused.

    The type has to be carried by an argument for the specialization to be chosen, as it
    is in :func:`kzeros`.  The imaginary part is dropped in the real specialization, where
    no caller reaches this with one worth keeping: the imaginary parts are spliced on the
    complex path alone.  Writing it this way is what lets one shared body carry the
    splice, since ``re + 1j * im`` cannot be spelled generically.
    """
    if prim_t is double:
        return re
    else:
        return re + 1j * im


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


cdef inline long long[::1] kviewi(double[::1] a, Py_ssize_t o, Py_ssize_t n):
    """``n`` whole numbers read off the float region at ``a[o:]``.

    A kernel handed its working space by its caller gets one buffer of one dtype and needs
    several -- a pivot vector is whole numbers, a phase-present flag is a byte.  Reading
    the same bytes at another type is what saves the caller from passing one array per
    dtype; a whole number is the width of a float, so the region is ``n`` long.
    """
    return <long long[:n]> <long long*> &a[o]


cdef inline unsigned char[::1] kviewb(double[::1] a, Py_ssize_t o, Py_ssize_t n):
    """``n`` bytes read off the float region at ``a[o:]``: eight to a float."""
    return <unsigned char[:n]> <unsigned char*> &a[o]


cdef inline prim_t[::1] kscratch(double[::1] a, Py_ssize_t o, Py_ssize_t n, prim_t z):
    """``n`` working values at ``z``'s type, read off the float region at ``a[o:]``.

    A kernel carrying a complex-step seed works at the dtype of the state, and the caller
    who owns its space has one buffer.  A complex value is two floats wide, so the region
    to reserve is ``2 * n`` either way and the real case uses half of it.
    """
    if prim_t is double:
        return <double[:n]> &a[o]
    else:
        return <double complex[:n]> <double complex*> &a[o]
