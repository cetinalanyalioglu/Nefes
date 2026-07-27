# cython: language_level=3
#
# Types for dense.py, read only by the ahead-of-time build.  The bodies stay plain
# Python and are shared with the numba and interpreted backends.
#
# The matrices are generic over `prim_t` so one source factors a real system (the
# equilibrium Newton step) and a complex128 one (the sound-speed sensitivity carrying a
# complex-step seed).  They are declared as contiguous typed memoryviews, which is what
# turns an indexed read into a machine load rather than a numpy call; every caller in
# this package already passes contiguous arrays.
#
# The pivots are a plain integer buffer, never a seeded quantity: the pivot is located
# on the real part precisely so the sequence cannot depend on an imaginary seed.
#
# These cannot raise -- singularity comes back as a return value -- so `noexcept nogil`
# costs nothing and keeps a call out of Python's error state.

cimport cython

from nefes.assembly._prim cimport kreal, prim_t

@cython.locals(n=Py_ssize_t, c=Py_ssize_t, r=Py_ssize_t, k=Py_ssize_t, best=Py_ssize_t,
               big=double, v=double, inv=prim_t, f=prim_t, swap=prim_t)
cpdef bint lu_factor(prim_t[:, ::1] A, long long[::1] piv) noexcept nogil

@cython.locals(n=Py_ssize_t, c=Py_ssize_t, r=Py_ssize_t, k=Py_ssize_t, p=Py_ssize_t,
               swap=prim_t, acc=prim_t)
cpdef void lu_solve(prim_t[:, ::1] A, long long[::1] piv, prim_t[::1] b, prim_t[::1] x) noexcept nogil

@cython.locals(n=Py_ssize_t, r=Py_ssize_t, c=Py_ssize_t)
cpdef bint lu_solve_copy(prim_t[:, ::1] A, prim_t[::1] b, prim_t[:, ::1] work,
                         long long[::1] piv, prim_t[::1] x) noexcept nogil
