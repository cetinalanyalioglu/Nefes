# cython: language_level=3
#
# Types for assemble.py, read only by the ahead-of-time build.  The bodies stay plain Python
# and are shared with the numba and interpreted backends.
#
# The two routines here sit at the top of the kernel layer: everything they call is compiled,
# and what is left is the walk itself -- the loops over nodes, edges, columns and rows.  That
# walk is why the module has to be compiled at all.  Interpreted it would run once per row of
# every complex-step column, which on a network of any size is where the whole assembly goes.
#
# The connectivity, the sparsity pattern and the element parameters are integer and real
# throughout.  `assemble_residual` is generic, since the reference dense Jacobian evaluates
# it on a seeded state; `jacobian_fill` is not, because it takes a real state and returns
# real derivatives, carrying the seed only in its own working arrays.
#
# The Python wrappers below the kernels are deliberately undeclared -- they read the compiled
# problem, allocate, and hand a sparse matrix back, none of which is kernel work.  Named,
# so that leaving one out stays a decision rather than an oversight: ``jacobian``,
# ``jacobian_dense``, ``_resolve_node_eps``, ``_marker_row``, ``_marker_s`` and
# ``_warm_cache``.  Each runs once per Newton step or once per assembly pass, against the
# per-edge sweep below them, so a Python call costs nothing measurable there.

cimport cython

# The gas-model ids, as C constants: this module dispatches on them per edge.
from nefes.thermo.api cimport (EQ_FROZEN, EQ_KERNEL, EQ_MARKER, EQ_TABLE,
                               PERFECT_GAS)

from nefes.assembly._prim cimport kview2, kviewi, kzeros, prim_t
# The edge-state slot indices, as C constants: they index the table inside the
# per-edge loops below, and read from the module dictionary each one is a lookup
# per edge per scalar.  `recover.pxd` declares them; this is where they are used.
from nefes.assembly.recover cimport ES_MDOT, NS_EST, recover_all, recover_edge
from nefes.thermo.edge_state cimport KE_STATE_SLOTS
from nefes.assembly.smooth cimport smooth_step
from nefes.elements.kernels cimport node_donor, node_residual

# ``cython.locals`` cannot spell a multi-word type, so the ones used here get names.
ctypedef long long i64
ctypedef double complex c128

# Read inside the kernels below, so it must be a C constant.
cdef double CS_H

@cython.locals(N=Py_ssize_t, E=Py_ssize_t, n=Py_ssize_t, e=Py_ssize_t, s=Py_ssize_t,
               n_scalars=Py_ssize_t, eps_n=double, mdot_e=prim_t[::1], Hd=prim_t[::1],
               phi_e=prim_t[::1], theta=prim_t, phi_up=prim_t)
cpdef void assemble_residual(i64[::1] edge_model, double[::1] tf, i64[::1] ti, long n_elem,
                             prim_t[:, ::1] x, double[::1] area, i64[::1] row_ptr,
                             i64[::1] col_edge, i64[::1] orient, i64[::1] tail_node,
                             i64[::1] head_node, i64[::1] node_rid, double[::1] npar_f,
                             i64[::1] npar_fptr, i64[::1] node_row_ptr, long transport_row0,
                             long marker_row, long marker_s, double eps, double[::1] node_eps,
                             double eps_fb, double kappa, prim_t[:, ::1] est, prim_t[::1] R,
                             double[:, ::1] nj_cache) except *

@cython.locals(lo=Py_ssize_t, hi=Py_ssize_t, mid=Py_ssize_t)
cpdef Py_ssize_t _find_slot(Py_ssize_t c, Py_ssize_t row, i64[::1] indptr,
                            i64[::1] indices) noexcept nogil

@cython.locals(n_solve=Py_ssize_t, E=Py_ssize_t, n_scalars=Py_ssize_t, H=double,
               has_marker=bint, N_nodes=Py_ssize_t, e=Py_ssize_t, v=Py_ssize_t,
               c=Py_ssize_t, nt=Py_ssize_t, nh=Py_ssize_t, nd=Py_ssize_t, nn=Py_ssize_t,
               n_t=Py_ssize_t, n_h=Py_ssize_t, e2=Py_ssize_t, k=Py_ssize_t, r=Py_ssize_t,
               s=Py_ssize_t, eps_nt=double, eps_nh=double,
               xc=c128[:, ::1], est=c128[:, ::1], Rc=c128[::1], est_base=c128[::1],
               donor_val=c128[:, ::1], donor_col=i64[::1], Z_col=c128[:], out=c128[:],
               seed=double[::1], phi_c=c128[::1], mdot_e=c128[::1],
               side=Py_ssize_t, nd=Py_ssize_t, end=Py_ssize_t, nn=Py_ssize_t,
               cplx=c128, n_row=Py_ssize_t, at_est=Py_ssize_t, at_R=Py_ssize_t,
               at_donor=Py_ssize_t, blk=c128[::1], col_block=double[::1],
               marker=c128, theta=c128, val=c128)
cpdef void jacobian_fill(i64[::1] edge_model, double[::1] tf, i64[::1] ti, long n_elem,
                         double[:, ::1] x, double[::1] area, i64[::1] row_ptr,
                         i64[::1] col_edge, i64[::1] orient, i64[::1] tail_node,
                         i64[::1] head_node, i64[::1] node_rid, double[::1] npar_f,
                         i64[::1] npar_fptr, i64[::1] node_row_ptr, long transport_row0,
                         long marker_row, long marker_s, long n_eq, i64[::1] indptr,
                         i64[::1] indices, double eps, double[::1] node_eps, double eps_fb,
                         double kappa, double[::1] Jdata, double[:, ::1] nj_cache) except *
