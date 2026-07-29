# cython: language_level=3
#
# Types for kernels.py, read only by the ahead-of-time build.  The bodies stay plain Python
# and are shared with the numba and interpreted backends.
#
# Both kernels are one long switch on the residual id, so every element's closure is
# compiled into the same function and the branch is a run-time test on an integer.  That is
# what the id dispatch is for, and it costs nothing here: the ids are C constants, so each
# test is an integer compare rather than a Python one.
#
# The connectivity and parameter arrays are read-only and real, and are declared so
# throughout.  Only the state -- the recovered edge table, the residual vector, and the
# transported scalar and mass-flow rows -- is generic over `prim_t`, and it reaches these
# kernels as whole rows of the solve state, hence contiguous.

cimport cython

from nefes.assembly._prim cimport kreal, ksqrt, prim_t
from nefes.assembly.smooth cimport fischer_burmeister, smooth_abs, smooth_min, smooth_pos, smooth_step

# ``cython.locals`` cannot spell a multi-word type, so the one used here gets a name.
ctypedef long long i64

# Read as arguments to a generic kernel, so they must be C constants: a Python float there
# would be the concrete argument the compiler picks the specialization from, and the complex
# path would then be asked to narrow its state to a real.
cdef double MIX_MIN_SMOOTH
cdef double MIX_MIN_SEED

# The residual ids, and the row indices of the recovered edge-state table.  Both are imported
# from elsewhere; declaring them here makes each dispatch test and each table lookup an
# integer operation rather than a Python one, and is local to this module.
cdef long CAVITY, CHOKED_NOZZLE_OUTLET, DUCT, FLAME_EQUILIBRIUM, FLAME_HEAT_RELEASE
cdef long FORCED_SPLITTER, ISEN_AREA_CHANGE, JUNCTION, LINEAR_RESISTANCE, LOSS
cdef long MASS_FLOW_INLET, MASS_FLOW_OUTLET, MASS_SOURCE, P_OUTLET, PIPE, PT_INLET
cdef long SUDDEN_AREA_CHANGE, TRANSFER_MATRIX, WALL
cdef long ES_AREA, ES_C, ES_M, ES_MDOT, ES_P, ES_PT, ES_RHO, ES_U

# Both bodies are declared local by local below.  Left to inference the intermediates become
# Python objects -- the arithmetic still gives the right answer, and runs some hundred times
# slower than the same expression in C.
@cython.locals(base=Py_ssize_t, deg=Py_ssize_t, pb=Py_ssize_t, i=Py_ssize_t, ei=Py_ssize_t,
               si=Py_ssize_t, acc=prim_t, w_sum=prim_t, wphi_sum=prim_t, unburnt=prim_t,
               mdot_in=prim_t, w=prim_t, theta=prim_t, mix=prim_t, mdot_mag=prim_t,
               msrc=double, Qdot=double)
# Neither raises, and everything they call is `noexcept nogil` too, so declaring them
# so removes the error check the compiler otherwise emits after every call -- and a
# residual sweep calls these per node, per edge and per advected scalar.  `nogil` is
# the stronger half: it makes the compiler refuse a Python operation here rather than
# emit one, which is what keeps the sweep honest as the element set grows.
cpdef prim_t node_donor(int n, long rid, int s, int marker_s, i64[::1] row_ptr,
                        i64[::1] col_edge, i64[::1] orient, double[::1] npar_f,
                        i64[::1] npar_fptr, double eps, prim_t[::1] mdot_e,
                        prim_t[::1] phi_e) noexcept nogil

# The port index, the port orientation sign and the residual row are integers; the element's
# own parameters are real (they are build-time constants, never functions of the flow state);
# everything read from the edge-state table or written to the residual is generic.
@cython.locals(base=Py_ssize_t, deg=Py_ssize_t, r0=Py_ssize_t, pb=Py_ssize_t, i=Py_ssize_t,
               e0=Py_ssize_t, e1=Py_ssize_t, ei=Py_ssize_t, se=Py_ssize_t, nfp=Py_ssize_t,
               s0=Py_ssize_t, s1=Py_ssize_t, si=Py_ssize_t, ss=Py_ssize_t,
               per_sigma=bint, broadcast=bint,
               A_star=double, a0=double, a1=double, la=double, ar=double, beta=double,
               cc=double, k_contr=double, k0=double, ki=double, K=double, sigma0=double,
               sigma=double, mdot_src=double, u_inj=double, p_spec=double, pt_spec=double,
               r_lin=double, loss_dir=double,
               rho=prim_t, c=prim_t, p=prim_t, mdot_out=prim_t, M=prim_t, gamma=prim_t,
               stag=prim_t, rho_t=prim_t, c_t=prim_t, expc=prim_t, mdot_crit=prim_t,
               acc=prim_t, pt_ref=prim_t, delta=prim_t, excl=prim_t, pt_min=prim_t,
               qi=prim_t, w=prim_t, q=prim_t, q0=prim_t, q1=prim_t, chi0=prim_t,
               loss0=prim_t, pteff0=prim_t, chi=prim_t, loss=prim_t, pteff=prim_t,
               mdot_in=prim_t, m_in=prim_t, xi=prim_t, choked=prim_t, kappa_term=prim_t,
               mom0=prim_t, mom1=prim_t, row=prim_t, r_mom=prim_t, q_small=prim_t,
               r_isen=prim_t, mdot_in_small=prim_t, rho_avg=prim_t, denom=prim_t,
               mdot_through=prim_t, u_ref=prim_t, u_abs=prim_t, q_signed=prim_t,
               flux0=prim_t, flux1=prim_t, mdot_abs=prim_t, pt_large=prim_t,
               sub_margin=prim_t)
cpdef void node_residual(int n, long rid, i64[::1] row_ptr, i64[::1] col_edge,
                         i64[::1] orient, double[::1] npar_f, i64[::1] npar_fptr,
                         double eps, double eps_fb, double kappa, prim_t[:, ::1] est,
                         prim_t[::1] R, i64[::1] node_row_ptr) noexcept nogil
