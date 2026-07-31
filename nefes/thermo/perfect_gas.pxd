# cython: language_level=3
#
# Types for perfect_gas.py, read only by the ahead-of-time build.  The bodies stay plain
# Python and are shared with the numba and interpreted backends.
#
# The recovery splits along the same line the module docstring describes.  The root
# itself is found in real arithmetic -- the iteration branches, which no derivative can
# be carried through -- so `_solve_density_real` is declared `double` throughout.  The
# imaginary part is attached afterwards, and only the routines that touch it are generic
# over `prim_t`.
#
# `_solve_density_real` is the one kernel here that can raise (a non-physical state, or a
# bracket that will not close), so it is declared with an error return rather than
# `noexcept`; density is positive, which makes -1.0 an unambiguous sentinel.

cimport cython

from nefes.assembly._prim cimport kreal, ksqrt, prim_t
# The sound speed is formed in one place for every gas model; a perfect gas is the frozen
# case by definition, its composition being fixed.
from nefes.thermo.kernel cimport frozen_sound_speed

@cython.locals(m2=double, lo=double, rho=double, hi=double, bracketed=bint, H=double,
               F=double, dF=double, rho_new=double)
cdef double _solve_density_real(double m, double p, double ht, double K) except? -1.0

@cython.locals(seed=prim_t)
cpdef prim_t _attach_density_imag(double rho_r, double f_rho, double f_m, double f_p,
                                  double f_h, prim_t m, prim_t p, prim_t ht) noexcept nogil

@cython.locals(mr=double, pr=double, hr=double, rho_r=double, m2=double, H=double,
               f_rho=double, f_m=double, f_p=double, f_h=double)
cpdef prim_t pg_solve_density(prim_t m, prim_t p, prim_t ht, double K) except *

@cython.locals(cp=double, R=double, T=prim_t, rho=prim_t, zero=prim_t, c=prim_t)
cpdef void pg_state(double[::1] tf, prim_t h, prim_t p, prim_t[::1] st)

@cython.locals(cp=double, R=double, gamma=double)
cpdef prim_t pg_total_pressure(double[::1] tf, prim_t M, prim_t p) noexcept nogil

@cython.locals(cp=double, R=double, T=prim_t, rho=prim_t, zero=prim_t, c=prim_t)
cpdef void pg_update(double[::1] tf, long long[::1] ti, prim_t[:] Z_el, prim_t h,
                     prim_t p, int mode, prim_t[::1] out) noexcept nogil
