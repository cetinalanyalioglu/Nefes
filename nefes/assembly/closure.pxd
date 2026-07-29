# cython: language_level=3
#
# Types for closure.py, read only by the ahead-of-time build.  The body stays plain
# Python and is shared with the numba and interpreted backends.
#
# This is the first module here to cimport a compiled *module* rather than a header:
# the density root lives in thermo/perfect_gas, and taking it this way is what makes the
# call between them a C call rather than a trip back through Python.  The two are
# compiled together, so the linkage is resolved at build time.
#
# ``comp`` is declared strided rather than contiguous: it reaches here as a column of the
# 2D solve state, whose entries are a row apart.  A contiguity claim would be rejected at
# the boundary, where numba simply accepts either.
#
# The returned pair is a Python tuple, which is a boxing cost per call.  It is paid once
# per edge recovery rather than inside any loop, and the recovery it precedes is a root
# find; converting the pair to an out-parameter would be worth doing only if it ever
# shows up against that.

cimport cython

# The gas-model ids, as C constants: this module dispatches on them per edge.
from nefes.thermo.api cimport (EQ_FROZEN, EQ_KERNEL, EQ_MARKER, EQ_TABLE,
                               PERFECT_GAS)

from nefes.thermo.perfect_gas cimport pg_solve_density, prim_t

@cython.locals(K=double, m=prim_t, rho=prim_t, u=prim_t, h=prim_t)
cpdef void closure_solve(long long model_id, double[::1] tf, long long[::1] ti,
                          prim_t mdot, prim_t p, prim_t h_t, prim_t[:] comp, prim_t area, prim_t[::1] out)
