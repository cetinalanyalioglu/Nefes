# cython: language_level=3
#
# Types for kernel.py, read only by the ahead-of-time build.  The bodies stay plain
# Python and are shared with the numba and interpreted backends.
#
# The module splits along the line its own docstring draws.  The element-potential Newton
# loop branches -- on damping, on convergence, on which polynomial interval a temperature
# falls in -- so no derivative can be carried through it, and it runs in real arithmetic
# throughout: everything from `equilibrate_hp` down is declared `double`.  The imaginary
# part is attached afterwards by the implicit function theorem, and only the routines that
# touch it are generic over `prim_t`.
#
# The reduced systems are handed to the in-kernel factorization rather than a library one
# (see assembly/dense.pxd), so nothing here needs a solver of its own.

cimport cython

# ``cython.locals`` cannot spell a multi-word type, so the two used here get names.
ctypedef unsigned char u8
ctypedef long long i64

# The engine's constants, as C globals.  Left Python, each use is a lookup in the module
# dictionary, an unboxing and arithmetic on objects rather than on doubles -- in the
# Newton loop's own control, and in ``RU``, which sits in the hottest expression the
# package has.  Declared here they are immediate operands, which is what they read as.
#
# A C global cannot be read from outside the module, so anything another module imports
# is published again at the foot of the body; ``RU`` is the only one, and its readers are
# on the once-per-solution path where a Python float costs nothing.
# The error a singular reduced system raises.  Held as a module constant rather than
# reached through ``np.linalg`` at the raise, which is three lookups to name a class.
cdef object LinAlgError

cdef double TRACE
cdef double LN_TRACE_CAP
cdef double RU
cdef double TOL
cdef double MOLE_FRAC_FLOOR
cdef double CONDENSED_INCLUDE_TOL
cdef long long MAX_ITER

from nefes.assembly._prim cimport (kcomplex, kexp, kimag, kiscomplex, klog, kreal,
                                   kscratch, ksqrt, kview2, kviewb,
                                  kviewi, kzeros, prim_t)
from nefes.assembly.dense cimport lu_factor, lu_solve, lu_solve_copy

# --- working space, sized here and owned by the caller -----------------------------
# Each says how many floats it wants; the caller reserves the sum once per assembly pass
# and the routines read their whole and byte regions off the same floats.
@cython.locals(dim=Py_ssize_t)
cpdef Py_ssize_t _hp_scratch_len(Py_ssize_t Ns, Py_ssize_t Ne, long long ng) noexcept nogil
@cython.locals(dim=Py_ssize_t)
cpdef Py_ssize_t _sens_scratch_len(Py_ssize_t Ns, Py_ssize_t Ne, long long ng) noexcept nogil
@cython.locals(dim=Py_ssize_t)
cpdef Py_ssize_t _cs_scratch_len(Py_ssize_t Ns, Py_ssize_t Ne, long long ng) noexcept nogil
@cython.locals(dim=Py_ssize_t)
cpdef Py_ssize_t _sound_scratch_len(Py_ssize_t Ns, Py_ssize_t Ne) noexcept nogil
cpdef Py_ssize_t equil_scratch_len(Py_ssize_t Ns, Py_ssize_t Ne, long long ng) noexcept nogil

# --- species thermodynamics -------------------------------------------------------
@cython.locals(Ns=Py_ssize_t, m=Py_ssize_t, j=Py_ssize_t, q=Py_ssize_t, k=Py_ssize_t,
               Tr=double, lnT=prim_t, Tinv=prim_t, Tinv2=prim_t, T2=prim_t, T3=prim_t, T4=prim_t,
               a1=double, a2=double, a3=double, a4=double, a5=double, a6=double, a7=double,
               b1=double, b2=double, cp=prim_t, h=prim_t, s=prim_t)
cpdef void species_thermo9(double[:, :, ::1] coeffs, double[:, ::1] Tint, prim_t T,
                           prim_t[::1] cpR, prim_t[::1] hRT, prim_t[::1] gRT) noexcept nogil

@cython.locals(Ns=Py_ssize_t, m=Py_ssize_t, j=Py_ssize_t, q=Py_ssize_t, k=Py_ssize_t,
               Tr=double, lnT=prim_t, Tinv=prim_t, Tinv2=prim_t, T2=prim_t, T3=prim_t, T4=prim_t,
               a1=double, a2=double, a3=double, a4=double, a5=double, a6=double, a7=double,
               b1=double, cp=prim_t, h=prim_t, sum_ncp=prim_t, sum_nh=prim_t)
# Returns its pair as a Python tuple, which the compiler boxes.  It is called on each
# step of the frozen temperature solve, which converges in a handful, so the cost is
# small; an out-parameter would remove it but cannot be typed generically -- the
# buffer's dtype would have to follow the arguments at run time.
cpdef void _mix_cp_h(double[:, :, ::1] coeffs, double[:, ::1] Tint, prim_t[::1] nj, prim_t T, prim_t[::1] out)

# --- the real Newton loop ---------------------------------------------------------
@cython.locals(Ns=Py_ssize_t, j=Py_ssize_t, amax=double, a2=double, a=double, lam=double,
               x=double, denom=double, lt=double)
cpdef double _cea_lambda(double[::1] nj, double ntot, double[::1] dln_nj,
                         double dln_n, double dln_T) noexcept nogil

@cython.locals(i=Py_ssize_t, j=Py_ssize_t, c=Py_ssize_t, it=Py_ssize_t, Ne=Py_ssize_t,
               Ns=Py_ssize_t, Nc=Py_ssize_t, dim=Py_ssize_t, scr=double[::1], cpR=double[::1],
               hRT=double[::1], gRT=double[::1], fj=double[::1], dln_nj=double[::1],
               rhs=double[::1], x=double[::1], flags=u8[::1],
               included=u8[::1], active_el=u8[::1],
               active_sp=u8[::1], bscale=double, n_active_gas=Py_ssize_t,
               ntot=double, T=double, sb0=double, uniform=double, flag=Py_ssize_t,
               nit=Py_ssize_t, n_reset=Py_ssize_t, a=Py_ssize_t, ok=bint, lnp=double,
               hhat_target=double, b=Py_ssize_t, sum_n=double, sum_nh=double, sum_nf=double,
               sum_nhf=double, ccoef=double, sum_nh_cond=double, k=Py_ssize_t, dln_n=double,
               dln_T=double, admitted=bint, conv=double, lam=double, bi=double, bih=double,
               rj=double, b_cond=double, r=Py_ssize_t, acc=double, w=double, xj=double,
               jc=Py_ssize_t, s=double, aij_nj=double, drive=double, a_ic=double, seed=double)
@cython.locals(M=double[:, ::1], Mlu=double[:, ::1], piv=i64[::1], pivblk=double[::1], scr=double[::1],
               need=Py_ssize_t)
cpdef void equilibrate_hp(double[:, :, ::1] coeffs, double[:, ::1] Tint, double[:, ::1] Af,
                          double[::1] b0, double h_target, double p, double p_ref,
                          double T_init, long long ng, double[::1] nj, double[:, ::1] Mout,
                          double[::1] scr_in, double[::1] out)

@cython.locals(i=Py_ssize_t, j=Py_ssize_t, c=Py_ssize_t, it=Py_ssize_t, Ne=Py_ssize_t,
               Ns=Py_ssize_t, Nc=Py_ssize_t, dim=Py_ssize_t, cpR=double[::1], hRT=double[::1],
               gRT=double[::1], fj=double[::1], dln_nj=double[::1], rhs=double[::1],
               x=double[::1], flags=u8[::1], included=u8[::1],
               active_el=u8[::1], active_sp=u8[::1], bscale=double,
               n_active_gas=Py_ssize_t, ntot=double, sb0=double, uniform=double,
               flag=Py_ssize_t, nit=Py_ssize_t, n_reset=Py_ssize_t, a=Py_ssize_t, ok=bint,
               lnp=double, b=Py_ssize_t, sum_n=double, sum_nf=double, k=Py_ssize_t,
               dln_n=double, admitted=bint, conv=double, lam=double, bi=double, rj=double,
               b_cond=double, r=Py_ssize_t, acc=double, w=double, xj=double, s=double,
               aij_nj=double, drive=double, a_ic=double, seed=double)
@cython.locals(M=double[:, ::1], Mlu=double[:, ::1], piv=i64[::1],
               scr=double[::1], need=Py_ssize_t)
cpdef tuple equilibrate_tp(double[:, :, ::1] coeffs, double[:, ::1] Tint, double[:, ::1] Af,
                           double[::1] b0, double T, double p, double p_ref,
                           long long ng, double[::1] nj)

# --- the imaginary part, spliced on afterwards ------------------------------------
@cython.locals(j=Py_ssize_t, i=Py_ssize_t, cc=Py_ssize_t, Ne=Py_ssize_t, Ns=Py_ssize_t,
               Nc=Py_ssize_t, dim=Py_ssize_t, cpR=double[::1], hRT=double[::1],
               gRT=double[::1], c=double[::1], sum_nh_gas=double, dy=double[::1], dlnp=double,
               dT=double, dntot=double, dnj=double[::1], bi=double, dln=double,
               work=double[:, ::1], piv=i64[::1], scr=double[::1], need=Py_ssize_t,
               r=Py_ssize_t)
# ``b0_imag`` arrives as the imaginary half of a complex array, so its entries are two
# doubles apart and it must be declared strided.
cpdef void _equil_sens(double T_r, double[:] nj_r, double ntot_r, double[:, ::1] M,
                       double[:, ::1] Af, double[:, :, ::1] coeffs, double[:, ::1] Tint,
                       double[:] b0_imag, double h_imag, double p_r, double p_imag,
                       long long ng, double[::1] scr_in, double[::1] out)

# What the compiled kernels here still do besides arithmetic, and why each is left:
#
#   `_equil_sens` and `equilibrate_hp_cs` each turn one buffer into an object, because
#   they hand a vector back inside a tuple.  One per solve, at a layer boundary that
#   exists for the reader; out-parameters would move the cost rather than remove it, as
#   the splice below showed -- what it saved on the call it spent on the views.
#
#   `equilibrium_sound_speed` reads `np` three times: twice to allocate when the caller's
#   working space is too narrow, once to name the error raised on a singular matrix.
#   Neither is reached on a solve that hands over space, which every assembly pass does.
#
#   `equilibrate_tp` allocates its own arrays through numpy.  It is the fixed-temperature
#   entry point, called once by a user rather than per edge, and has no caller wanting to
#   own its space.
#
# `tests/test_backend_coverage.py` holds the routines that may do none of this.

# The splice, declared: which of the two solves it is on comes from ``kiscomplex``, which
# the compiler answers, so every argument below can carry a C type and the call is a C
# call.  Results go into space the caller owns rather than back as a tuple.
@cython.locals(Ne=Py_ssize_t, Ns=Py_ssize_t, i=Py_ssize_t, j=Py_ssize_t, need=Py_ssize_t,
               b0_imag=double[::1], sens_scr=double[::1], sens_out=double[::1],
               dnj=double[::1])
cpdef void _attach_equil_imag(double T_r, double[::1] nj_r, double ntot_r, double[:, ::1] M,
                              double[:, ::1] Af, double[:, :, ::1] coeffs, double[:, ::1] Tint,
                              prim_t[:] b0, prim_t h, prim_t p, long long ng,
                              double[::1] scr_in, prim_t[::1] nj_out, prim_t[::1] out)

# The complex-step seed is attached here.  ``equilibrate_hp_cs`` runs the real solve and
# hands its converged reduced matrix to the splice; the arrays that cross between them are
# real, and only the value carried back out is generic.
@cython.locals(j=Py_ssize_t, i=Py_ssize_t, Ne=Py_ssize_t, Ns=Py_ssize_t, dim=Py_ssize_t,
               nj=double[::1], b0r=double[::1], M=double[:, ::1], scr=double[::1],
               T_r=double, ntot_r=double, own=Py_ssize_t, need=Py_ssize_t,
               hp_at=Py_ssize_t, sens_at=Py_ssize_t, out_at=Py_ssize_t,
               hp_out=double[::1], T_r=double, ntot_r=double,
               flag=Py_ssize_t, nit=Py_ssize_t)
cpdef void equilibrate_hp_cs(double[:, :, ::1] coeffs, double[:, ::1] Tint, double[:, ::1] Af,
                             prim_t[:] b0, prim_t h, prim_t p, double p_ref, double T_init,
                             long long ng, double[:] nj_init, double[::1] scr_in,
                             prim_t[::1] nj_out, prim_t[::1] out)

@cython.locals(nj=prim_t[::1], hp=prim_t[::1], Ns=Py_ssize_t,
               Ne=Py_ssize_t, Ns=Py_ssize_t, cut=Py_ssize_t, full=Py_ssize_t,
               cs_scr=double[::1], snd_scr=double[::1],
               flag=Py_ssize_t, nit=Py_ssize_t)
cpdef void equil_state_cs(double[:, :, ::1] coeffs, double[:, ::1] Tint, double[:, ::1] Af,
                           prim_t[:] b0, prim_t h, prim_t p, double p_ref, double T_init,
                           long long ng, double[:] nj_init, double[::1] scr_in, prim_t[::1] out)

# The equilibrium sound speed re-equilibrates at fixed entropy: one factorization of the
# sensitivity matrix serves both right-hand sides, so it is factored here rather than solved
# twice (see assembly/dense.pxd).
@cython.locals(i=Py_ssize_t, j=Py_ssize_t, Ne=Py_ssize_t, Ns=Py_ssize_t, blk=prim_t[::1],
               o=Py_ssize_t, cpR=prim_t[::1],
               hRT=prim_t[::1], gRT=prim_t[::1], dim=Py_ssize_t, Msens=prim_t[:, ::1],
               rhsT=prim_t[::1], rhsP=prim_t[::1], k=Py_ssize_t, sum_nh=prim_t, maxn=double,
               floor=double, piv=i64[::1], xT=prim_t[::1], xP=prim_t[::1], dlnn_dlnT=prim_t,
               dlnn_dlnP=prim_t, dVdT=prim_t, dVdP=prim_t, cp_eq=prim_t, V=prim_t, Cv=prim_t,
               gamma_s=prim_t, a2=prim_t, bi=prim_t, bih=prim_t, nr=double, active=bint,
               dln_nj_dlnT=prim_t, s=prim_t, values=Py_ssize_t)
cpdef prim_t equilibrium_sound_speed(double[:, :, ::1] coeffs, double[:, ::1] Tint,
                                     double[:, ::1] Af, prim_t[::1] nj, prim_t ntot,
                                     prim_t T, prim_t p, long long ng,
                                     double[::1] scr_in) except *

# --- the frozen (unburnt) leg -----------------------------------------------------
@cython.locals(T=double, h=double, cp_mix=double, f=double, dT=double)
cpdef void _frozen_T_real(double[:, :, ::1] coeffs, double[:, ::1] Tint, double[::1] nj,
                           double h_target, double T_init, double[::1] out)

cpdef prim_t _attach_frozen_imag(double T_r, double cp_mix, prim_t iseed) noexcept nogil

@cython.locals(f=Py_ssize_t, Nf=Py_ssize_t, scr=double[::1], cpR=double[::1],
               hRT=double[::1], gRT=double[::1], s=prim_t, Hk=double)
cpdef prim_t _frozen_comp_seed(double[:, :, ::1] coeffs, double[:, ::1] Tint,
                               prim_t[::1] n_feed, prim_t h, double T_r)

@cython.locals(k=Py_ssize_t, f=Py_ssize_t, n_real=double[::1], scr=double[::1],
               T_r=double, cp_mix_r=double,
               iseed=prim_t, T=prim_t, ntot=prim_t, R_mix=prim_t, rho=prim_t, cp_c=prim_t,
               gamma=prim_t, c=prim_t, sum_ncp_r=double, mix_r=double[::1],
               scr=prim_t[::1], scr_r=double[::1], Nf=Py_ssize_t)
cpdef void frozen_state_from_moles_cs(double[:, :, ::1] feed_coeffs, double[:, ::1] feed_Tint,
                                       prim_t[::1] n_feed, prim_t h, prim_t p, double T_init, prim_t[::1] st)
