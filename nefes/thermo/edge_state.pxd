# cython: language_level=3
#
# Types for edge_state.py, read only by the ahead-of-time build.  The bodies stay plain
# Python and are shared with the numba and interpreted backends.
#
# This module is the network's side of the thermochemistry: it unpacks the flat (tf, ti)
# bundle, forms the thermodynamic point an edge is at, and calls the equilibrium engine.
# The bundle is read-only and real, so `tf` and `ti` are declared as such throughout; the
# state an edge carries is generic, and travels as `prim_t`.
#
# The kinetic-energy root is solved on real parts alone -- it brackets and bisects, which
# no derivative survives -- so everything from `_ke_root_real` down is `double`.  The
# imaginary part is attached afterwards by `_attach_ke_state`, declared at the foot.

cimport cython

from nefes.assembly._prim cimport (kcomplex, kimag, kiscomplex, kreal, kscratch,
                                   kview2, kview3, kzeros, prim_t)
from nefes.assembly.smooth cimport marker_gate

# The equilibrium engine, reached as C functions rather than by name.  Without these the
# innermost reacting call -- one per edge per Newton step per complex-step column -- would
# go out through the module dictionary and box every argument on the way, which costs far
# more than the solve behind it.
# The sizers are here for the same reason, and are easy to overlook because they look
# like arithmetic: each is three integers boxed and a call out through the dictionary.
from nefes.thermo.kernel cimport (_cs_scratch_len, _sound_scratch_len, equil_scratch_len,
                                  equil_state_cs, equilibrate_hp_cs,
                                  equilibrium_sound_speed, frozen_state_from_moles_cs)

# ``cython.locals`` cannot spell a multi-word type, so the ones used here get names.
ctypedef long long i64
ctypedef double complex c128

# Read as an argument to a generic kernel, so it must be a C constant.  Left a Python float
# it would be the concrete argument the compiler picks the specialization from, and the
# complex path would then be asked to narrow its state to a real.
cdef Py_ssize_t KE_STATE_SLOTS
cdef Py_ssize_t STATE_SLOT
cdef double MARKER_GATE_WIDTH

# Read inside a nogil kernel.  Imported from thermo.kernel, and re-exported by nobody, so
# making it a C constant here is local.
cdef double RU

# The kinetic-energy root's own control, as C globals.  Left Python they are fetched from
# the module dictionary and compared against boxed doubles -- inside a bracket-and-bisect
# loop that runs for every edge of every residual evaluation, which is the hottest place
# in the package for a dictionary lookup to sit.  None is read outside this module.
cdef double KE_ROOT_TOL
cdef long long KE_ROOT_MAX_STEPS
cdef long long KE_BRACKET_MAX_DOUBLES
cdef double KE_WARM_PROBE
cdef double KE_WARM_COARSE
cdef double KE_WARM_GROWTH
cdef long long KE_WARM_TRIES
cdef Py_ssize_t _OFF_BLOCKS

# --- unpacking the packed bundle --------------------------------------------------
@cython.locals(Ne=Py_ssize_t, Ns=Py_ssize_t, MI=Py_ssize_t, MIm1=Py_ssize_t, Nf=Py_ssize_t,
               K=Py_ssize_t, Np=Py_ssize_t, o_ew=Py_ssize_t, o=Py_ssize_t)
@cython.locals(Ne=Py_ssize_t, Ns=Py_ssize_t, MI=Py_ssize_t, MIm1=Py_ssize_t,
               Nf=Py_ssize_t, K=Py_ssize_t)
cpdef Py_ssize_t _product_base(i64[::1] ti) noexcept nogil

@cython.locals(Ne=Py_ssize_t, Ns=Py_ssize_t, MI=Py_ssize_t, MIm1=Py_ssize_t)
cpdef Py_ssize_t _weights_at(i64[::1] ti) noexcept nogil

@cython.locals(Ne=Py_ssize_t, Ns=Py_ssize_t, MI=Py_ssize_t, MIm1=Py_ssize_t, K=Py_ssize_t)
cpdef Py_ssize_t _feed_base(i64[::1] ti) noexcept nogil

@cython.locals(Ne=Py_ssize_t, Ns=Py_ssize_t, MI=Py_ssize_t, MIm1=Py_ssize_t,
               Nf=Py_ssize_t, K=Py_ssize_t, Np=Py_ssize_t, o=Py_ssize_t,
               o_ew=Py_ssize_t, ew=double[::1], prod_A=double[:, ::1],
               prod_coeffs=double[:, :, ::1], prod_Tint=double[:, ::1])
cpdef tuple _product_blocks(double[::1] tf, i64[::1] ti)

@cython.locals(Ne=Py_ssize_t, Ns=Py_ssize_t, MI=Py_ssize_t, MIm1=Py_ssize_t, Nf=Py_ssize_t,
               K=Py_ssize_t, o=Py_ssize_t)
cpdef tuple _feed_blocks(double[::1] tf, i64[::1] ti)

@cython.locals(i=Py_ssize_t, Ne=Py_ssize_t, Ns=Py_ssize_t, MI=Py_ssize_t, MIm1=Py_ssize_t,
               K=Py_ssize_t, o=Py_ssize_t, Z=prim_t[::1], k=Py_ssize_t, acc=prim_t)
cpdef prim_t[::1] _xi_to_Z(double[::1] tf, i64[::1] ti, prim_t[::1] xi)

# --- the burnt (equilibrium) leg --------------------------------------------------
@cython.locals(i=Py_ssize_t, j=Py_ssize_t, Ne=Py_ssize_t, Np=Py_ssize_t, ng=Py_ssize_t,
               MI=Py_ssize_t, MIm1=Py_ssize_t, o=Py_ssize_t, o_w=Py_ssize_t,
               p_ref=double, T_init=double, b0=prim_t[:], sb=double, nj_init=double[:],
               coeffs=double[:, :, ::1], Tint=double[:, ::1], Af=double[:, ::1], ew=double[::1],
               T=prim_t, rho=prim_t, c=prim_t, ntot=prim_t, full=prim_t[::1])
cpdef void eq_kernel_state_from_Z(double[::1] tf, i64[::1] ti, prim_t[::1] Z_el, prim_t h, prim_t p, prim_t[::1] st)

@cython.locals(i=Py_ssize_t, j=Py_ssize_t, Ne=Py_ssize_t, Np=Py_ssize_t, ng=Py_ssize_t,
               MI=Py_ssize_t, MIm1=Py_ssize_t, o=Py_ssize_t, o_w=Py_ssize_t,
               p_ref=double, T_init=double, b0=prim_t[:], sb=double, nj_init=double[:],
               T_start=double, has_cache=bint, rho=prim_t, c=prim_t, T=prim_t, ntot=prim_t,
               coeffs=double[:, :, ::1], Tint=double[:, ::1], Af=double[:, ::1], ew=double[::1],
               nj=prim_t[::1],
               cut=Py_ssize_t, span=Py_ssize_t, solve_span=Py_ssize_t,
               state_at=Py_ssize_t, hp=prim_t[::1], st=prim_t[::1],
               cs_scr=double[::1], snd_scr=double[::1])
cpdef void eq_kernel_state_from_Z_warm(double[::1] tf, i64[::1] ti, prim_t[::1] Z_el,
                                        prim_t h, prim_t p, double[::1] cache, prim_t[::1] st)

@cython.locals(Z=prim_t[::1])
cpdef void eq_kernel_state_warm(double[::1] tf, i64[::1] ti, prim_t[::1] xi, prim_t h,
                                 prim_t p, double[::1] cache, prim_t[::1] st)

@cython.locals(Z=prim_t[::1])
cpdef void eq_kernel_state(double[::1] tf, i64[::1] ti, prim_t[::1] xi, prim_t h, prim_t p, prim_t[::1] st)

# --- the unburnt (frozen) leg -----------------------------------------------------
# The feed blocks come back in a tuple, so they arrive as Python objects unless declared,
# and the frozen solve below is a C call that cannot take one.
@cython.locals(f=Py_ssize_t, Nf=Py_ssize_t, K=Py_ssize_t, T_init_fr=double,
               MI=Py_ssize_t, MIm1=Py_ssize_t, o=Py_ssize_t,
               Nfeed=double[:, ::1], feed_coeffs=double[:, :, ::1], feed_Tint=double[:, ::1],
               n_feed=prim_t[::1], k=Py_ssize_t, acc=prim_t, T=prim_t, rho=prim_t,
               c=prim_t, ntot=prim_t)
cpdef void eq_frozen_state(double[::1] tf, i64[::1] ti, prim_t[::1] xi, prim_t h, prim_t p, prim_t[::1] st)

# --- the marker-gated blend of the two --------------------------------------------
# These and the two legs above take the composition contiguous.  Only the three
# kinetic-energy entry points below accept it strided, as it arrives from the solve
# state, and they make it contiguous once before anything else touches it.
@cython.locals(leg=prim_t[::1], g=prim_t, Tf=prim_t, rf=prim_t, cf=prim_t, Wf=prim_t,
               Te=prim_t, re=prim_t, ce=prim_t, We=prim_t)
cpdef void eq_marker_state(double[::1] tf, i64[::1] ti, prim_t[::1] xi, prim_t marker,
                            prim_t h, prim_t p, prim_t[::1] st)

@cython.locals(leg=prim_t[::1], g=prim_t, Tf=prim_t, rf=prim_t, cf=prim_t, Wf=prim_t,
               Te=prim_t, re=prim_t, ce=prim_t, We=prim_t)
cpdef void eq_marker_state_warm(double[::1] tf, i64[::1] ti, prim_t[::1] xi, prim_t marker,
                                 prim_t h, prim_t p, double[::1] cache, prim_t[::1] st)

@cython.locals(gamma=prim_t)
# The three helpers the blended and root-solving paths write through.
cpdef prim_t[::1] _blend_slot(double[::1] cache, prim_t z)
cpdef prim_t[::1] _inner_slot(double[::1] cache, prim_t z)

@cython.locals(i=Py_ssize_t)
cpdef void _blend_into(prim_t[::1] st, prim_t[::1] leg, prim_t g)

@cython.locals(st=prim_t[::1])
cpdef prim_t _ke_inner_rho(int frozen, double[::1] tf, i64[::1] ti, prim_t[::1] xi,
                           prim_t h, prim_t p, double[::1] cache)

cpdef prim_t eq_total_pressure(prim_t M, prim_t p, prim_t T, prim_t c, prim_t W) noexcept nogil

# --- the kinetic-energy coupling --------------------------------------------------
# Every compiled caller builds this vector itself, so it is contiguous; declaring it so
# is also what lets the call specialize, since a contiguous-to-strided conversion and a
# specialization cannot both be inferred at once.
cpdef void _ke_inner_state(int frozen, double[::1] tf, i64[::1] ti, prim_t[::1] xi,
                            prim_t h, prim_t p, double[::1] cache, prim_t[::1] st)

@cython.locals(rho=double, h=double, f=double, rho_new=double)
cpdef double _ke_secant(int frozen, double[::1] tf, i64[::1] ti, double[::1] xi_r, double k,
                        double p_r, double ht_r, double[::1] cache, double a, double fa,
                        double b, double fb)

@cython.locals(flux=double, k=double, slot=Py_ssize_t, attempt=Py_ssize_t, rho_lo=double,
               h=double, f_lo=double, rho_hi=double, fb=double, bracketed=bint, rho=double,
               rho_seed=double, f_seed=double, step=double, b=double, a=double, fa=double)
cpdef double _ke_root_real(int frozen, double[::1] tf, i64[::1] ti, double[::1] xi_r,
                           double mdot_r, double p_r, double ht_r, double area_r,
                           double[::1] cache)

# Only ever reached with a seed in play, so it is declared complex outright rather than
# generic.  The composition is the exception: it arrives real whenever the seed sits on one
# of the scalars, so it is left untyped and copied into a complex buffer inside.
#
# ``pack_equilibrium`` is undeclared for a different reason: it builds the bundle once
# per network, from Python objects, and is never on a solve path at all.
@cython.locals(p_r=double, area_r=double, mdot_r=double, n_xi=Py_ssize_t, i=Py_ssize_t,
               xc=prim_t[::1], xr=prim_t[::1], eps=double, inner_h=prim_t, rho_h=double,
               rho_r=double, gp=double, rho0=prim_t, u0=prim_t, g0=prim_t, im_hs=double)
cpdef void _ke_state_complex(int frozen, double[::1] tf, i64[::1] ti, prim_t[::1] xi,
                             prim_t mdot, prim_t p, prim_t ht, prim_t area,
                             double[::1] cache, double h_s, prim_t[::1] st)

# The dispatcher, declared: the type question it exists to ask is `kiscomplex`, which
# the compiler answers, so the branch is folded and the arm not taken is dropped.
cpdef void _attach_ke_state(int frozen, double[::1] tf, i64[::1] ti, prim_t[::1] xi,
                            prim_t mdot, prim_t p, prim_t ht, prim_t area,
                            double[::1] cache, double h_s, prim_t[::1] st)

# What is left crossing into Python here, and why:
#
#   `_product_blocks` and `_feed_blocks` return their views in a tuple, which makes an
#   object of each.  Four and three per closure respectively, against a closure of some
#   thousands of nanoseconds; splitting each into one function per view would remove them
#   and cost more in repetition than it saves.

# The layers above the dispatcher, declared.  They are on the per-edge path -- a recovery
# runs for every edge of every residual evaluation -- and left undeclared each call boxed
# four memoryviews and five scalars on the way in, three times over for one recovery.
# Declared, the boxing happens once, where the dispatch genuinely needs it.
@cython.locals(i=Py_ssize_t, n=Py_ssize_t, xi_c=prim_t[::1], xi_r=double[::1], h_s=double)
cpdef void _ke_solve(int frozen, double[::1] tf, i64[::1] ti, prim_t[:] xi, prim_t mdot,
                      prim_t p, prim_t ht, prim_t area, double[::1] cache, prim_t[::1] st)

cpdef void eq_kernel_state_ke_warm(double[::1] tf, i64[::1] ti, prim_t[:] xi, prim_t mdot,
                                    prim_t p, prim_t ht, prim_t area, double[::1] cache, prim_t[::1] st)

cpdef void eq_frozen_state_ke(double[::1] tf, i64[::1] ti, prim_t[:] xi, prim_t mdot,
                               prim_t p, prim_t ht, prim_t area, double[::1] cache, prim_t[::1] st)

@cython.locals(Tf=prim_t, rf=prim_t, cf=prim_t, Wf=prim_t, Te=prim_t, re=prim_t,
               ce=prim_t, We=prim_t, leg=prim_t[::1], g=prim_t)
cpdef void eq_marker_state_ke_warm(double[::1] tf, i64[::1] ti, prim_t[:] xi, prim_t marker,
                                    prim_t mdot, prim_t p, prim_t ht, prim_t area,
                                    double[::1] cache, prim_t[::1] st)
