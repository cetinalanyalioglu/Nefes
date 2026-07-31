# cython: language_level=3
#
# Types for recover.py, read only by the ahead-of-time build.  The bodies stay plain Python
# and are shared with the numba and interpreted backends.
#
# This is the refresh that stands between the solve state and the element residuals: one
# edge's unknowns in, its full recovered state out.  Everything that crosses it is generic
# over `prim_t` except the geometry and the warm-start cache, which are real by construction.
#
# The composition and the output column are declared strided.  Both are columns of a
# two-dimensional table, whose entries are a row apart.
#
# `enrich_caloric` is deliberately undeclared, so it stays ordinary Python inside the
# compiled module.  It runs once per converged solution rather than once per residual, and
# it takes its derivatives by seeding a real state, which is numpy work rather than kernel
# work.
#
# `frozen_acoustic` is undeclared for the same reason.  It runs once per acoustic table, off
# a converged real state, and it reads the packed product block through numpy reshapes, which
# have no place in a typed body.

cimport cython

from nefes.assembly._prim cimport kscratch, kzeros, prim_t
from nefes.assembly.closure cimport closure_solve
# ``thermo_state_warm`` is deliberately not among these.  Its only callers here are in
# ``enrich_caloric``, which runs once per converged solution rather than per residual and
# is left uncompiled; a C declaration cannot be reached from a body with no types in it.
from nefes.thermo.api cimport (EQ_FROZEN, EQ_KERNEL, EQ_MARKER, EQ_TABLE,
                               PERFECT_GAS)
from nefes.thermo.api cimport thermo_state, thermo_total_pressure
from nefes.thermo.edge_state cimport (KE_STATE_SLOTS, eq_frozen_state_ke,
                                      eq_kernel_state_ke_warm, eq_marker_state_ke_warm)

# ``cython.locals`` cannot spell a multi-word type, so the one used here gets a name.
ctypedef long long i64

# Read inside the kernels below.  Imported from elsewhere, and declaring them here makes
# each model test and each table write an integer operation rather than a Python one.  A C
# constant cannot be read from outside the module, so recover.py publishes the table's row
# indices again -- they are part of its interface, and every other module reads them.
cdef double RU
cdef long PERFECT_GAS, EQ_KERNEL, EQ_FROZEN, EQ_MARKER
cdef long ES_MDOT, ES_P, ES_HT, ES_RHO, ES_U, ES_T, ES_C, ES_M, ES_PT, ES_AREA
cdef long ES_W, ES_CP, ES_DHDRHO, ES_DHDP, NS_EST

cpdef prim_t[::1] _state_slot(double[::1] cache, prim_t z)


@cython.locals(rho=prim_t, h=prim_t, T=prim_t, c=prim_t, W=prim_t, st=prim_t[::1],
               u=prim_t, M=prim_t, pt=prim_t, gamma=prim_t)
cpdef void recover_edge(long model_id, double[::1] tf, i64[::1] ti, prim_t mdot, prim_t p,
                        prim_t ht, double area, prim_t[:] Z_el, prim_t marker,
                        prim_t[:] out, double[::1] nj_io) except *

@cython.locals(E=Py_ssize_t, e=Py_ssize_t, has_marker=bint, Z_el=prim_t[:], marker=prim_t,
               out=prim_t[:], seed=double[::1])
cpdef void recover_all(i64[::1] edge_model, double[::1] tf, i64[::1] ti, prim_t[:, ::1] x,
                       double[::1] area, long n_elem, long marker_row, prim_t[:, ::1] est,
                       double[:, ::1] nj_cache) except *
