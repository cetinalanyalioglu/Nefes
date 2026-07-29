# cython: language_level=3
#
# Types for api.py, read only by the ahead-of-time build.  The bodies stay plain Python
# and are shared with the numba and interpreted backends.
#
# This is the gas-model boundary: one integer chooses the model and the rest of the package
# never sees which.  Compiled, that choice is a run-time test as it is everywhere else, so
# each entry point holds every model's call and the compiler keeps them all.
#
# The composition is declared strided throughout.  It reaches here as a column of the
# two-dimensional solve state, whose entries are a row apart, and a perfect-gas network
# leaves it empty.

cimport cython

# The gas-model ids, as C globals.  Every dispatch below compares against them, and a
# dispatch runs for every edge of every residual evaluation -- left Python each comparison
# is an integer boxed, a lookup in the module dictionary and a comparison of two objects,
# four of them to reach the last branch.  Published again at the foot of the body, since
# they are part of the model vocabulary and are imported all over.
cdef long long PERFECT_GAS
cdef long long EQ_KERNEL
cdef long long EQ_TABLE
cdef long long EQ_FROZEN
cdef long long EQ_MARKER

from nefes.assembly._prim cimport kzeros, prim_t
from nefes.thermo.edge_state cimport eq_frozen_state, eq_kernel_state, eq_kernel_state_warm, eq_total_pressure
from nefes.thermo.perfect_gas cimport pg_state, pg_total_pressure, pg_update

# ``cython.locals`` cannot spell a multi-word type, so the one used here gets a name.
ctypedef long long i64

@cython.locals(n=Py_ssize_t, i=Py_ssize_t, Z=prim_t[::1])
cpdef prim_t[::1] _packed(prim_t[:] Z_el)

cpdef void thermo_update(int model_id, double[::1] tf, i64[::1] ti, prim_t[:] Z_el,
                         prim_t h, prim_t p, int mode, prim_t[::1] out) except *

cpdef void thermo_state(int model_id, double[::1] tf, i64[::1] ti, prim_t[:] Z_el,
                         prim_t h, prim_t p, prim_t[::1] st)

cpdef void thermo_state_warm(int model_id, double[::1] tf, i64[::1] ti, prim_t[:] Z_el,
                              prim_t h, prim_t p, double[::1] cache, prim_t[::1] st)

cpdef prim_t thermo_total_pressure(int model_id, double[::1] tf, prim_t M, prim_t p,
                                   prim_t T, prim_t c, prim_t W) except *
