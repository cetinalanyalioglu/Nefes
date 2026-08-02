"""Compiled (``@njit``) chemistry kernel: the element-potential equilibrium engine.

This is the single equilibrium and thermodynamics engine of the thermochemistry.
It reads the canonical **9-term** NASA arrays that ``SpeciesSet.nasa9_arrays()`` packs, into
which both NASA-7 Cantera YAML and NASA-9 NASA Glenn / CEA ``thermo.inp`` data are reduced.
It solves chemical equilibrium, at HP and at TP, and evaluates species and mixture
thermodynamics together with the equilibrium speed of sound.
Being numba-compiled, it runs inside the network's ``@njit`` residual and Jacobian loop, via
:mod:`nefes.thermo.edge_state`, and behind the public ``Thermo``, ``equilibrate_HP`` and
``mixture_properties`` API, via :mod:`nefes.thermo.equilibrate` and
:mod:`nefes.thermo.species`.
The thermochemistry therefore has one implementation throughout, and its correctness is pinned
against Cantera (``test_cantera_validation``).

Canonical 9-term NASA form (per temperature interval, coefficients
``[a1..a7, b1, b2]``):

    cp/R = a1 T^-2 + a2 T^-1 + a3 + a4 T + a5 T^2 + a6 T^3 + a7 T^4
    h/RT = -a1 T^-2 + a2 ln(T)/T + a3 + a4 T/2 + a5 T^2/3 + a6 T^3/4
           + a7 T^4/5 + b1/T
    s/R  = -a1 T^-2/2 - a2 T^-1 + a3 ln(T) + a4 T + a5 T^2/2 + a6 T^3/3
           + a7 T^4/4 + b2

A NASA-7 polynomial is the special case ``a1 = a2 = 0``, so the same evaluator
serves both data sources.  Units are ``mol`` throughout: the universal gas constant
is per mole, moles ``n_j`` are [mol/kg], element weights and molar masses [kg/mol].

Differentiation contract (shared with :mod:`nefes.thermo.perfect_gas`): the Newton
equilibrium loop branches (damping, convergence, interval choice), so it runs in
**real** arithmetic; complex-step seeds on ``(b0, h, p)`` are attached afterward by
the implicit-function theorem through the converged reduced matrix.  Interval
selection branches only on ``T.real`` so the chosen polynomial stays complex-analytic,
which also makes the species-thermodynamics and frozen-property path (used by
:func:`mixture_properties` and ``SpeciesSet.cp_R`` and friends) fully
complex-transparent.
"""

import cython
from numpy.linalg import LinAlgError

from nefes.thermo.constants import R_UNIVERSAL as RU  # universal gas constant [J/(mol*K)]

from .._backend import jit_kernels

if not cython.compiled:  # a compiled build cimports these instead
    from ..assembly._prim import (
        kcomplex,
        kexp,
        kimag,
        kiscomplex,
        klog,
        kreal,
        kscratch,
        ksqrt,
        kview2,
        kviewb,
        kviewi,
        kzeros,
    )
    from ..assembly.dense import lu_factor, lu_solve, lu_solve_copy

# Equilibrium-solver controls.
MAX_ITER = 300
TOL = 1.0e-11
TRACE = 1.0e-8  # mole-fraction threshold: "major" vs "trace" species
LN_TRACE_CAP = 9.2103404  # -ln(1e-4): caps trace-species growth per step
# Floor on a species mole fraction inside ``log``: at low temperature an active species'
# moles can underflow to exactly zero, and ``log(0) = -inf`` would then poison the
# element/energy sums through ``n_j f_j = 0 * (-inf) = NaN``.  Flooring the argument keeps
# ``f_j`` finite; the vanishing moles still contribute ~0 to every sum.
MOLE_FRAC_FLOOR = 1.0e-300
# A condensed phase is admitted to the product set when forming it would lower the Gibbs
# energy, i.e. its potential undercuts the element-potential combination by this margin
# (dimensionless g/RT); dropped again when its moles vanish.
CONDENSED_INCLUDE_TOL = 1.0e-8


# ---------------------------------------------------------------------------
# Canonical 9-term species thermodynamics
# ---------------------------------------------------------------------------
def species_thermo9(coeffs, Tint, T, cpR, hRT, gRT):
    """Fill ``cp/R, h/RT, g/RT`` for every species at temperature ``T``.

    Parameters
    ----------
    coeffs : numpy.ndarray
        Canonical 9-term coefficients, shape ``(Ns, MI, 9)``.
    Tint : numpy.ndarray
        Interior temperature breakpoints, shape ``(Ns, MI-1)``, padded with ``+inf``.
    T : float or complex
        Temperature [K].  The interval is chosen on ``T.real`` so a complex
        perturbation never changes it.
    cpR, hRT, gRT : numpy.ndarray
        Output buffers of length ``Ns`` for ``cp/R``, ``h/RT`` and ``g/RT``; their
        dtype follows ``T``.
    """
    Ns = coeffs.shape[0]
    m = Tint.shape[1]
    Tr = kreal(T)
    lnT = klog(T)
    Tinv = 1.0 / T
    Tinv2 = Tinv * Tinv
    T2 = T * T
    T3 = T2 * T
    T4 = T3 * T
    for j in range(Ns):
        k = 0
        for q in range(m):
            if Tint[j, q] <= Tr:
                k += 1
        a1 = coeffs[j, k, 0]
        a2 = coeffs[j, k, 1]
        a3 = coeffs[j, k, 2]
        a4 = coeffs[j, k, 3]
        a5 = coeffs[j, k, 4]
        a6 = coeffs[j, k, 5]
        a7 = coeffs[j, k, 6]
        b1 = coeffs[j, k, 7]
        b2 = coeffs[j, k, 8]
        cp = a1 * Tinv2 + a2 * Tinv + a3 + a4 * T + a5 * T2 + a6 * T3 + a7 * T4
        h = (
            -a1 * Tinv2
            + a2 * lnT * Tinv
            + a3
            + a4 * T / 2.0
            + a5 * T2 / 3.0
            + a6 * T3 / 4.0
            + a7 * T4 / 5.0
            + b1 * Tinv
        )
        s = -a1 * Tinv2 / 2.0 - a2 * Tinv + a3 * lnT + a4 * T + a5 * T2 / 2.0 + a6 * T3 / 3.0 + a7 * T4 / 4.0 + b2
        cpR[j] = cp
        hRT[j] = h
        gRT[j] = h - s


def _mix_cp_h(coeffs, Tint, nj, T, out):
    """Mixture ``Σ n_j cp_j/R`` into ``out[0]`` and ``Σ n_j h_j/RT`` into ``out[1]``."""
    Ns = coeffs.shape[0]
    m = Tint.shape[1]
    Tr = kreal(T)
    lnT = klog(T)  # the a2*lnT/T term of the NASA-9 enthalpy
    Tinv = 1.0 / T
    Tinv2 = Tinv * Tinv
    T2 = T * T
    T3 = T2 * T
    T4 = T3 * T
    sum_ncp = nj[0] * 0.0
    sum_nh = nj[0] * 0.0
    for j in range(Ns):
        k = 0
        for q in range(m):
            if Tint[j, q] <= Tr:
                k += 1
        a1 = coeffs[j, k, 0]
        a2 = coeffs[j, k, 1]
        a3 = coeffs[j, k, 2]
        a4 = coeffs[j, k, 3]
        a5 = coeffs[j, k, 4]
        a6 = coeffs[j, k, 5]
        a7 = coeffs[j, k, 6]
        b1 = coeffs[j, k, 7]
        cp = a1 * Tinv2 + a2 * Tinv + a3 + a4 * T + a5 * T2 + a6 * T3 + a7 * T4
        h = (
            -a1 * Tinv2
            + a2 * lnT * Tinv
            + a3
            + a4 * T / 2.0
            + a5 * T2 / 3.0
            + a6 * T3 / 4.0
            + a7 * T4 / 5.0
            + b1 * Tinv
        )
        sum_ncp += nj[j] * cp
        sum_nh += nj[j] * h
    out[0] = sum_ncp
    out[1] = sum_nh


# ---------------------------------------------------------------------------
# Working space, owned by the caller
# ---------------------------------------------------------------------------
# An equilibrium solve is a couple of microseconds warm and wants about a dozen working
# arrays.  Reaching one costs tens of nanoseconds where the kernels are compiled at run
# time and several hundred where they are compiled ahead of it, so on a network solved
# thousands of times the arrays cost more than the arithmetic in them.  The remedy is to
# take the space from the caller, who has one buffer to hand for the whole assembly pass;
# the routines below each say how much of it they want, and read their whole and byte
# regions off the same floats (see ``kviewi`` / ``kviewb`` / ``kscratch``).
#
# Every one of them still works when handed nothing: too small a buffer, or none, and it
# allocates its own exactly as it always did.  That is what keeps the public entry points
# and the tests calling them unchanged.


def _hp_scratch_len(Ns, Ne, ng):
    """Floats :func:`equilibrate_hp` wants: its vectors, its pivots, and its flags."""
    dim = Ne + 2 + (Ns - ng)
    return 5 * Ns + 2 * dim + dim * dim + dim + (((Ns - ng) + Ne + Ns + 7) // 8)


def _sens_scratch_len(Ns, Ne, ng):
    """Floats :func:`_equil_sens` wants."""
    dim = Ne + 2 + (Ns - ng)
    return 4 * Ns + 2 * dim + dim * dim + dim


def _cs_scratch_len(Ns, Ne, ng):
    """Floats :func:`equilibrate_hp_cs` wants, its two callees included.

    The trailing ``Ne`` is the splice's elemental seed, which it reads off ``b0`` an
    entry at a time rather than through numpy.
    """
    dim = Ne + 2 + (Ns - ng)
    # The two tails are the splice's: ``Ne`` for the elemental seed it reads off ``b0``,
    # then the state it writes back, sized for the complex case at two floats a value.
    return Ns + Ne + dim * dim + _hp_scratch_len(Ns, Ne, ng) + _sens_scratch_len(Ns, Ne, ng) + Ne + Ns + 2 + 2 * Ns + 8


def _sound_scratch_len(Ns, Ne):
    """Floats :func:`equilibrium_sound_speed` wants.

    Its working values follow the dtype of the state, so the region is sized for the
    complex case (two floats to a value) and the real case uses half of it.
    """
    dim = Ne + 1
    return 2 * (3 * Ns + dim * dim + 4 * dim) + dim


def equil_scratch_len(Ns, Ne, ng):
    """Floats one whole equilibrium state costs its caller.

    The width a caller reserves per solve so that nothing below it allocates: the
    complex-step-capable solve and the sound speed that follows it.

    Parameters
    ----------
    Ns : int
        Product species, gaseous and condensed.
    Ne : int
        Elements.
    ng : int
        Gaseous species; ``Ns - ng`` are the condensed ones.

    Returns
    -------
    int
        Length of the float buffer to hand in.

    Examples
    --------
    >>> equil_scratch_len(12, 3, 12) > 0
    True
    """
    # The trailing width is the state itself: the moles and the four scalars the solve
    # returns, at two floats a value so the complex path fits in the same room.
    return _cs_scratch_len(Ns, Ne, ng) + _sound_scratch_len(Ns, Ne) + 2 * Ns + 8


# ---------------------------------------------------------------------------
# Element-potential HP equilibrium (CEA, Gordon & McBride NASA RP-1311)
# ---------------------------------------------------------------------------
def _cea_lambda(nj, ntot, dln_nj, dln_n, dln_T):
    """CEA correction-damping factor in ``(0, 1]`` (RP-1311 eqs 3.1-3.3)."""
    Ns = nj.shape[0]
    amax = 5.0 * abs(dln_n)
    a2 = 5.0 * abs(dln_T)
    if a2 > amax:
        amax = a2
    for j in range(Ns):
        if nj[j] / ntot >= TRACE:
            a = abs(dln_nj[j])
            if a > amax:
                amax = a
    lam = 1.0
    if amax > 2.0:
        lam = 2.0 / amax
    for j in range(Ns):
        x = nj[j] / ntot
        if x < TRACE and dln_nj[j] > 0.0:
            denom = dln_nj[j] - dln_n
            if denom > 1.0e-300:
                lt = (-klog(x) - LN_TRACE_CAP) / denom
                if 0.0 < lt < lam:
                    lam = lt
    return lam


def equilibrate_hp(coeffs, Tint, Af, b0, h_target, p, p_ref, T_init, ng, nj, Mout, scr_in, out):
    """Solve HP equilibrium in place (gas + condensed); write ``(T, ntot, flag, nit)`` to ``out``.

    Species ``0..ng-1`` are gaseous; ``ng..Ns-1`` are pure condensed phases at unit activity
    (``mu_c/RT = g_c/RT``, no mole-fraction or pressure term), whose moles are direct Newton
    unknowns.  ``ntot`` returned is the **gas** mole total (a condensed phase carries no
    volume), so the caller's ``rho = p/(R ntot T)`` is the bulk gas density.  ``nj`` is
    in/out (warm start -> converged moles [mol/kg]); ``Mout`` receives the converged reduced
    ``(Ne+2+Nc)x(Ne+2+Nc)`` matrix for the IFT seed.  A condensed phase is included when it
    lowers the Gibbs energy (``g_c/RT < sum_i a_ic pi_i``) and dropped when its moles vanish;
    the phase set is decided on the real state, so the complex-step derivative stays exact.
    ``scr_in`` is working space of at least :func:`_hp_scratch_len` floats; anything shorter
    (an empty array included) is ignored and the space allocated here instead.
    """
    Ne = Af.shape[0]
    Ns = Af.shape[1]
    Nc = Ns - ng
    dim = Ne + 2 + Nc

    # Working storage, in one piece and preferably the caller's.  The solve converges in
    # microseconds, so a dozen separate allocations is a real fraction of it -- and dearer
    # still once these kernels are compiled ahead of time, where an array comes back
    # through numpy rather than from numba's allocator.
    need = _hp_scratch_len(Ns, Ne, ng)
    if scr_in.shape[0] >= need:
        scr = scr_in
    else:
        scr = kzeros(need, 0.0)
    cpR = scr[0:Ns]
    hRT = scr[Ns : 2 * Ns]
    gRT = scr[2 * Ns : 3 * Ns]
    fj = scr[3 * Ns : 4 * Ns]
    dln_nj = scr[4 * Ns : 5 * Ns]
    rhs = scr[5 * Ns : 5 * Ns + dim]  # zeroed per iteration below
    x = scr[5 * Ns + dim : 5 * Ns + 2 * dim]  # fully written by the reduced solve

    # A condensed species is never given a correction of its own -- it moves as a direct
    # unknown -- and the damping factor reads the whole vector, so those entries have to be
    # zero going in.  Handed a used buffer they are whatever the last solve left.
    for j in range(ng, Ns):
        dln_nj[j] = 0.0
        fj[j] = 0.0

    flags = kviewb(scr, 5 * Ns + 2 * dim + dim * dim + dim, Nc + Ne + Ns)
    included = flags[0:Nc]  # written in full by the phase seeding below
    active_el = flags[Nc : Nc + Ne]  # both written in full by the compaction below
    active_sp = flags[Nc + Ne : Nc + Ne + Ns]

    # The reduced matrix is built in the caller's ``Mout`` directly.  It is rebuilt from
    # scratch on every iteration and read by nobody in between, so the converged one is
    # simply the last one written -- which is exactly what ``Mout`` is for.
    M = Mout
    # Receives a copy of M per solve and is never read before written, so it can share the
    # block above.
    Mlu = kview2(scr, 5 * Ns + 2 * dim, dim, dim)
    piv = kviewi(scr, 5 * Ns + 2 * dim + dim * dim, dim)

    # Element / species compaction (CEA keep_el-keep_sp, located on the real abundance): an
    # element with zero gram-atoms carries no products, so its balance row is null -> singular.
    # Drop such elements and every species containing one.  All elements present -> a no-op.
    bscale = 0.0
    for i in range(Ne):
        if b0[i] > bscale:
            bscale = b0[i]
    for i in range(Ne):
        active_el[i] = b0[i] > 1.0e-13 * bscale
    n_active_gas = 0
    for j in range(Ns):
        ok = True
        for i in range(Ne):
            if not active_el[i] and Af[i, j] != 0.0:
                ok = False
                break
        active_sp[j] = ok
        if ok and j < ng:
            n_active_gas += 1
    for j in range(Ns):
        if not active_sp[j]:
            nj[j] = 0.0
    # Seed the condensed phase set from any warm-started positive moles.
    for c in range(Nc):
        if nj[ng + c] > 0.0 and active_sp[ng + c]:
            included[c] = True
        else:
            nj[ng + c] = 0.0
            included[c] = False

    ntot = 0.0
    for j in range(ng):
        ntot += nj[j]
    T = T_init

    # Uniform cold guess (well-conditioned start): gram-atoms spread over the active gas species.
    sb0 = 0.0
    for i in range(Ne):
        sb0 += b0[i]
    uniform = sb0 / (2.0 * n_active_gas)
    if ntot <= 0.0:  # no (or fully condensed) warm start -> seed the gas uniformly
        for j in range(ng):
            nj[j] = uniform if active_sp[j] else 0.0
        ntot = n_active_gas * uniform

    flag = 0
    nit = 0
    n_reset = 0
    for it in range(MAX_ITER):
        nit = it + 1
        species_thermo9(coeffs, Tint, T, cpR, hRT, gRT)
        lnp = klog(p / p_ref)
        for j in range(ng):
            if active_sp[j]:
                # floor the mole fraction inside log so an underflowed active species stays finite
                xj = nj[j] / ntot
                if xj < MOLE_FRAC_FLOOR:
                    xj = MOLE_FRAC_FLOOR
                fj[j] = gRT[j] + klog(xj) + lnp
            else:
                fj[j] = 0.0
        hhat_target = h_target / (RU * T)

        for a in range(dim):
            rhs[a] = 0.0
            for b in range(dim):
                M[a, b] = 0.0

        # gas sums
        sum_n = 0.0
        sum_nh = 0.0
        sum_nf = 0.0
        sum_nhf = 0.0
        ccoef = 0.0
        for j in range(ng):
            sum_n += nj[j]
            sum_nh += nj[j] * hRT[j]
            sum_nf += nj[j] * fj[j]
            sum_nhf += nj[j] * hRT[j] * fj[j]
            ccoef += nj[j] * (cpR[j] + hRT[j] * hRT[j])
        # condensed enthalpy (energy balance) and heat capacity (energy diagonal)
        sum_nh_cond = 0.0
        for c in range(Nc):
            if included[c]:
                jc = ng + c
                sum_nh_cond += nj[jc] * hRT[jc]
                ccoef += nj[jc] * cpR[jc]

        # Element-balance rows (gas coefficients; condensed columns; total-abundance rhs).
        # The element-element block sum_j Af[i,j] Af[k,j] nj[j] is symmetric, so only its upper
        # triangle is formed and mirrored; and the two border columns are exactly the total-mole
        # and energy rows transposed, so those are copied rather than summed a second time.
        for i in range(Ne):
            bi = 0.0
            bih = 0.0
            rj = 0.0
            for k in range(i, Ne):
                s = 0.0
                for j in range(ng):
                    s += Af[i, j] * Af[k, j] * nj[j]
                M[i, k] = s
                M[k, i] = s
            for j in range(ng):
                aij_nj = Af[i, j] * nj[j]
                bi += aij_nj
                bih += aij_nj * hRT[j]
                rj += aij_nj * fj[j]
            M[i, Ne] = bi
            M[i, Ne + 1] = bih
            M[Ne, i] = bi
            M[Ne + 1, i] = bih
            b_cond = 0.0
            for c in range(Nc):
                if included[c]:
                    a_ic = Af[i, ng + c]
                    M[i, Ne + 2 + c] = a_ic
                    b_cond += a_ic * nj[ng + c]
            rhs[i] = b0[i] - (bi + b_cond) + rj

        M[Ne, Ne] = sum_n - ntot
        M[Ne, Ne + 1] = sum_nh
        rhs[Ne] = ntot - sum_n + sum_nf

        # energy (HP) row: total enthalpy = gas + condensed
        M[Ne + 1, Ne] = sum_nh
        M[Ne + 1, Ne + 1] = ccoef
        rhs[Ne + 1] = hhat_target - (sum_nh + sum_nh_cond) + sum_nhf
        for c in range(Nc):
            if included[c]:
                M[Ne + 1, Ne + 2 + c] = hRT[ng + c]

        # condensed equilibrium rows: g_c/RT = sum_i a_ic pi_i (- h_c/RT dln_T)
        for c in range(Nc):
            r = Ne + 2 + c
            if included[c]:
                for i in range(Ne):
                    M[r, i] = Af[i, ng + c]
                M[r, Ne + 1] = hRT[ng + c]
                rhs[r] = gRT[ng + c]
            else:
                M[r, r] = 1.0
                rhs[r] = 0.0

        # decouple every dropped element (its balance row is null -> identity)
        for i in range(Ne):
            if not active_el[i]:
                for k in range(dim):
                    M[i, k] = 0.0
                    M[k, i] = 0.0
                M[i, i] = 1.0
                rhs[i] = 0.0

        if not lu_solve_copy(M, rhs, Mlu, piv, x):
            # A warm seed made the reduced matrix singular.  Re-seed to the uniform cold guess
            # (gas) with every condensed phase dropped, and retry; capped so a genuinely
            # rank-deficient system still terminates.
            if n_reset >= 2:
                break
            n_reset += 1
            for j in range(ng):
                nj[j] = uniform if active_sp[j] else 0.0
            for c in range(Nc):
                nj[ng + c] = 0.0
                included[c] = False
            ntot = n_active_gas * uniform
            T = T_init
            continue

        dln_n = x[Ne]
        dln_T = x[Ne + 1]

        # Admit any excluded condensed phase whose formation would lower the Gibbs energy
        # (``g_c/RT < sum_i a_ic pi_i``), BEFORE taking the gas step.  With a carbon-rich mixture
        # the gas alone cannot hold the excess element and the gas-only step is infeasible, so the
        # phase must enter first; seed it to absorb about half of its most-constraining element,
        # then rebuild the reduced system with the new phase set.
        admitted = False
        for c in range(Nc):
            if (not included[c]) and active_sp[ng + c]:
                drive = gRT[ng + c]
                for i in range(Ne):
                    drive -= Af[i, ng + c] * x[i]
                if drive < -CONDENSED_INCLUDE_TOL:
                    seed = 0.0
                    for i in range(Ne):
                        if Af[i, ng + c] > 0.0:
                            s = 0.5 * b0[i] / Af[i, ng + c]
                            if seed == 0.0 or s < seed:
                                seed = s
                    included[c] = True
                    nj[ng + c] = seed if seed > 0.0 else 1.0e-6
                    admitted = True
        if admitted:
            continue

        # gas corrections (condensed dln_nj stay 0 -> inert in the CEA damping factor)
        conv = 0.0
        for j in range(Ns):
            dln_nj[j] = 0.0
        for j in range(ng):
            acc = dln_n + hRT[j] * dln_T - fj[j]
            for i in range(Ne):
                acc += Af[i, j] * x[i]
            dln_nj[j] = acc
            w = (nj[j] / ntot) * abs(acc)
            if w > conv:
                conv = w
        # condensed mole-change contributes to the convergence metric
        for c in range(Nc):
            if included[c] and nj[ng + c] > 0.0:
                w = abs(x[Ne + 2 + c]) / nj[ng + c]
                if w > conv:
                    conv = w

        if conv < TOL and abs(dln_T) < TOL and abs(dln_n) < TOL:
            flag = 1  # M is Mout, so the converged matrix is already handed back
            break

        lam = _cea_lambda(nj, ntot, dln_nj, dln_n, dln_T)
        for j in range(ng):
            nj[j] = nj[j] * kexp(lam * dln_nj[j])
        ntot = ntot * kexp(lam * dln_n)
        T = T * kexp(lam * dln_T)
        # condensed moles update directly; a phase that goes non-positive is dropped
        for c in range(Nc):
            if included[c]:
                nj[ng + c] += lam * x[Ne + 2 + c]
                if nj[ng + c] <= 0.0:
                    nj[ng + c] = 0.0
                    included[c] = False

    ntot = 0.0
    for j in range(ng):
        ntot += nj[j]
    out[0] = T
    out[1] = ntot
    out[2] = flag
    out[3] = nit


# ---------------------------------------------------------------------------
# Complex-step seed via the implicit function theorem
# ---------------------------------------------------------------------------
def _equil_sens(T_r, nj_r, ntot_r, M, Af, coeffs, Tint, b0_imag, h_imag, p_r, p_imag, ng, scr_in, out):
    """Imaginary parts of the converged equilibrium state, into ``out``.

    ``out[0]`` takes ``dT``, ``out[1]`` ``dntot``, and ``out[2:2 + Ns]`` the per-species
    ``dnj``; it must be at least ``Ns + 2`` long.

    ``M`` is the augmented ``(Ne+2+Nc)`` reduced matrix; the pressure terms involve gas
    species only (a condensed phase carries no ``ln p`` in its potential), and the condensed
    equilibrium rows have no direct ``(h, p, b0)`` dependence so their RHS is zero.  Gas
    sensitivities follow the log relation; condensed mole sensitivities are read off directly.
    """
    Ne = Af.shape[0]
    Ns = Af.shape[1]
    Nc = Ns - ng
    dim = Ne + 2 + Nc

    # One working buffer, cut into the six vectors and the square copy this routine needs,
    # and preferably the caller's rather than one of its own.
    need = _sens_scratch_len(Ns, Ne, ng)
    if scr_in.shape[0] >= need:
        scr = scr_in
    else:
        scr = kzeros(need, 0.0)
    cpR = scr[0:Ns]
    hRT = scr[Ns : 2 * Ns]
    gRT = scr[2 * Ns : 3 * Ns]
    species_thermo9(coeffs, Tint, T_r, cpR, hRT, gRT)

    c = scr[3 * Ns : 3 * Ns + dim]
    # A condensed equilibrium row has no direct dependence on the state being stepped, so
    # its right-hand side is zero -- which a used buffer will not be.
    for r in range(Ne + 2, dim):
        c[r] = 0.0
    sum_nh_gas = 0.0
    for j in range(ng):
        sum_nh_gas += nj_r[j] * hRT[j]
    for i in range(Ne):
        bi = 0.0
        for j in range(ng):
            bi += Af[i, j] * nj_r[j]
        c[i] = b0_imag[i] + (bi / p_r) * p_imag
    c[Ne] = (ntot_r / p_r) * p_imag
    c[Ne + 1] = h_imag / (RU * T_r) + (sum_nh_gas / p_r) * p_imag

    dy = scr[3 * Ns + dim : 3 * Ns + 2 * dim]
    work = kview2(scr, 3 * Ns + 2 * dim, dim, dim)
    piv = kviewi(scr, 4 * Ns + 2 * dim + dim * dim, dim)
    if not lu_solve_copy(M, c, work, piv, dy):
        raise LinAlgError("equilibrium sensitivity matrix is singular")

    dlnp = p_imag / p_r
    out[0] = T_r * dy[Ne + 1]
    out[1] = ntot_r * dy[Ne]
    dnj = out[2 : 2 + Ns]
    for j in range(ng):
        dln = dy[Ne] + hRT[j] * dy[Ne + 1] - dlnp
        for i in range(Ne):
            dln += Af[i, j] * dy[i]
        dnj[j] = nj_r[j] * dln
    for cc in range(Nc):
        dnj[ng + cc] = dy[Ne + 2 + cc]


def _attach_equil_imag(T_r, nj_r, ntot_r, M, Af, coeffs, Tint, b0, h, p, ng, scr_in, nj_out, out):
    """Write the equilibrium state with IFT-spliced imaginary parts into the caller's space.

    ``out[0]`` takes the temperature and ``out[1]`` the total moles; ``nj_out`` takes the
    moles, one per species.  Both follow the dtype of ``(b0, h, p)``, which is what the
    caller is on: the three cross together, a complex-step column carrying all of them as
    complex128 whichever holds the seed.

    Nothing is handed back, and nothing here asks what type a *value* has.
    Which of the two solves this is comes from :func:`kiscomplex`, which the compiler answers
    rather than the run.
    Compiled, it is a constant and the branch it guards is dropped, which is what lets every
    argument above be given a C type.
    Asked of a value instead, the call itself would cross into Python and cost several hundred
    nanoseconds, once per solve, and a reacting assembly pass makes tens of thousands.

    ``scr_in`` is working space of at least :func:`_sens_scratch_len` floats *plus* ``Ne``
    for the elemental seed; anything shorter and the sensitivity solve allocates its own.
    """
    Ne = Af.shape[0]
    Ns = Af.shape[1]
    if not kiscomplex(h) and not kiscomplex(p) and not kiscomplex(b0[0]):
        out[0] = T_r
        out[1] = ntot_r
        for j in range(Ns):
            nj_out[j] = nj_r[j]
        return

    # The elemental seed, read off b0 an entry at a time rather than through numpy: a
    # compiled build has no array here to take the imaginary half of, and an interpreted
    # one is copying Ne floats.
    need = _sens_scratch_len(Ns, Ne, ng)
    if scr_in.shape[0] >= need + Ne + Ns + 2:
        b0_imag = scr_in[need : need + Ne]
        sens_scr = scr_in[0:need]
        sens_out = scr_in[need + Ne : need + Ne + Ns + 2]
    else:  # too short to divide; the sensitivity solve allocates its own as it always did
        b0_imag = kzeros(Ne, 0.0)
        sens_scr = scr_in[0:0]
        sens_out = kzeros(Ns + 2, 0.0)
    for i in range(Ne):
        b0_imag[i] = kimag(b0[i])

    _equil_sens(T_r, nj_r, ntot_r, M, Af, coeffs, Tint, b0_imag, kimag(h), kreal(p), kimag(p), ng, sens_scr, sens_out)
    out[0] = kcomplex(T_r, sens_out[0], h)
    out[1] = kcomplex(ntot_r, sens_out[1], h)
    for j in range(Ns):
        nj_out[j] = kcomplex(nj_r[j], sens_out[2 + j], h)


def equilibrate_hp_cs(coeffs, Tint, Af, b0, h, p, p_ref, T_init, ng, nj_init, scr_in, nj_out, out):
    """Complex-step-capable HP equilibrium: real solve + IFT-spliced imaginary part.

    On the complex path ``(b0, h, p)`` are complex128, even where the imaginary part is
    zero, since the consumer recovers a whole complex column.  ``nj_init`` is a starting
    guess only and stays real: the solve reads its real part either way.  ``ng`` is the
    number of gaseous species (``ng..Ns-1`` are condensed).  ``scr_in`` is working space of
    at least :func:`_cs_scratch_len` floats, covering this routine and the two it calls;
    anything shorter is ignored and each allocates its own.

    ``nj_out`` takes the moles, one per product; ``out`` takes ``(T, ntot, flag, nit)``
    and must be four long.  Both follow the dtype of ``(b0, h, p)``.
    """
    Ne = Af.shape[0]
    Ns = Af.shape[1]
    dim = Ne + 2 + (Ns - ng)
    # The real solve's inputs and its reduced matrix, taken in one piece: the matrix is
    # handed on to the splice below, which reads it and nothing else.
    own = Ns + Ne + dim * dim
    need = _cs_scratch_len(Ns, Ne, ng)
    if scr_in.shape[0] >= need:
        scr = scr_in
    else:
        scr = kzeros(need, 0.0)
    nj = scr[0:Ns]
    b0r = scr[Ns : Ns + Ne]
    for j in range(Ns):
        nj[j] = kreal(nj_init[j])
    for i in range(Ne):
        b0r[i] = kreal(b0[i])
    M = kview2(scr, Ns + Ne, dim, dim)
    # What is left over is the two callees' in turn: the solve finishes before the splice
    # reads its matrix, so their regions could overlap, but keeping them apart costs a few
    # hundred floats and removes the question.
    hp_at = own
    sens_at = own + _hp_scratch_len(Ns, Ne, ng)
    out_at = sens_at + _sens_scratch_len(Ns, Ne, ng) + Ne + Ns + 2
    hp_out = scr[out_at + 2 * Ns + 4 : out_at + 2 * Ns + 8]
    equilibrate_hp(
        coeffs, Tint, Af, b0r, kreal(h), kreal(p), p_ref, float(T_init), ng, nj, M, scr[hp_at:sens_at], hp_out
    )
    T_r = hp_out[0]
    ntot_r = hp_out[1]
    flag = int(hp_out[2])
    nit = int(hp_out[3])
    _attach_equil_imag(T_r, nj, ntot_r, M, Af, coeffs, Tint, b0, h, p, ng, scr[sens_at:out_at], nj_out, out)
    out[2] = flag
    out[3] = nit


def equil_state_cs(coeffs, Tint, Af, b0, h, p, p_ref, T_init, ng, nj_init, scr_in, out):
    """HP equilibrium reduced to ``(T, rho, c_eq, ntot, flag, nit)`` in ``out``; dtype-generic.

    ``scr_in`` is working space of at least :func:`equil_scratch_len` floats, covering both
    the solve and the sound speed; anything shorter is ignored.
    """
    Ne = Af.shape[0]
    Ns = Af.shape[1]
    cut = _cs_scratch_len(Ns, Ne, ng)
    full = cut + _sound_scratch_len(Ns, Ne)
    if scr_in.shape[0] >= full:
        cs_scr = scr_in[0:cut]
        snd_scr = scr_in[cut:full]
    else:  # too short to divide; each callee allocates its own
        cs_scr = scr_in[0:0]
        snd_scr = scr_in[0:0]
    # The moles and the four scalars go into the tail of the same region, so nothing here
    # reaches for space of its own either.
    Ns = Af.shape[1]
    if scr_in.shape[0] >= full + 2 * Ns + 8:
        nj = kscratch(scr_in, full, Ns, h)
        hp = kscratch(scr_in, full + 2 * Ns, 4, h)
    else:
        nj = kzeros(Ns, h)
        hp = kzeros(4, h)
    equilibrate_hp_cs(coeffs, Tint, Af, b0, h, p, p_ref, T_init, ng, nj_init, cs_scr, nj, hp)
    out[0] = hp[0]
    out[1] = p / (RU * hp[1] * hp[0])
    out[2] = equilibrium_sound_speed(coeffs, Tint, Af, nj, hp[1], hp[0], p, ng, snd_scr)
    out[3] = hp[1]
    out[4] = hp[2]
    out[5] = hp[3]


# ---------------------------------------------------------------------------
# Fixed-temperature (TP) equilibrium
# ---------------------------------------------------------------------------
def equilibrate_tp(coeffs, Tint, Af, b0, T, p, p_ref, ng, nj, out):
    """Solve TP equilibrium (gas + condensed) at fixed ``T`` in place.

    ``out`` takes ``(ntot, flag, nit)`` and must be three long.  Written through rather
    than returned, so that nothing in a compiled kernel builds a Python object: the
    one caller is ordinary Python and makes the tuple there, where it was going anyway.

    The fixed-temperature companion of :func:`equilibrate_hp`: the reduced CEA system drops the
    energy row and the ``d ln T`` unknown, leaving the element-potential + total-mole block plus
    one direct mole unknown per included condensed phase (``dim = Ne+1+Nc``).  Species ``0..ng-1``
    are gaseous; ``ng..Ns-1`` are pure condensed phases at unit activity.  ``ntot`` is the gas
    mole total.  Real arithmetic (the public TP path is not complex-stepped).
    """
    Ne = Af.shape[0]
    Ns = Af.shape[1]
    Nc = Ns - ng
    dim = Ne + 1 + Nc

    # One buffer, read at the widths this wants, as the HP solve above does: naming numpy
    # here is a lookup and a call out of the module before any memory is reached, eleven
    # times over.
    need = 5 * Ns + 3 * dim + 2 * dim * dim + (((Nc + Ne + Ns) + 7) // 8)
    scr = kzeros(need, 0.0)
    cpR = scr[0:Ns]
    hRT = scr[Ns : 2 * Ns]
    gRT = scr[2 * Ns : 3 * Ns]
    fj = scr[3 * Ns : 4 * Ns]
    dln_nj = scr[4 * Ns : 5 * Ns]
    rhs = scr[5 * Ns : 5 * Ns + dim]
    x = scr[5 * Ns + dim : 5 * Ns + 2 * dim]
    M = kview2(scr, 5 * Ns + 2 * dim, dim, dim)
    # scratch for the per-iteration reduced solve, which leaves M itself intact
    Mlu = kview2(scr, 5 * Ns + 2 * dim + dim * dim, dim, dim)
    piv = kviewi(scr, 5 * Ns + 2 * dim + 2 * dim * dim, dim)

    flags = kviewb(scr, 5 * Ns + 3 * dim + 2 * dim * dim, Nc + Ne + Ns)
    included = flags[0:Nc]  # must start clear: no condensed phase is present yet
    active_el = flags[Nc : Nc + Ne]  # both written in full by the compaction below
    active_sp = flags[Nc + Ne : Nc + Ne + Ns]

    # element / species compaction on the real abundance (mirrors equilibrate_hp)
    bscale = 0.0
    for i in range(Ne):
        if b0[i] > bscale:
            bscale = b0[i]
    for i in range(Ne):
        active_el[i] = b0[i] > 1.0e-13 * bscale
    n_active_gas = 0
    for j in range(Ns):
        ok = True
        for i in range(Ne):
            if not active_el[i] and Af[i, j] != 0.0:
                ok = False
                break
        active_sp[j] = ok
        if ok and j < ng:
            n_active_gas += 1
    for j in range(Ns):
        if not active_sp[j]:
            nj[j] = 0.0
    for c in range(Nc):
        if nj[ng + c] > 0.0 and active_sp[ng + c]:
            included[c] = True
        else:
            nj[ng + c] = 0.0
            included[c] = False

    ntot = 0.0
    for j in range(ng):
        ntot += nj[j]

    sb0 = 0.0
    for i in range(Ne):
        sb0 += b0[i]
    uniform = sb0 / (2.0 * n_active_gas)
    if ntot <= 0.0:
        for j in range(ng):
            nj[j] = uniform if active_sp[j] else 0.0
        ntot = n_active_gas * uniform

    flag = 0
    nit = 0
    n_reset = 0
    for it in range(MAX_ITER):
        nit = it + 1
        species_thermo9(coeffs, Tint, T, cpR, hRT, gRT)
        lnp = klog(p / p_ref)
        for j in range(ng):
            if active_sp[j]:
                xj = nj[j] / ntot
                if xj < MOLE_FRAC_FLOOR:
                    xj = MOLE_FRAC_FLOOR
                fj[j] = gRT[j] + klog(xj) + lnp
            else:
                fj[j] = 0.0

        for a in range(dim):
            rhs[a] = 0.0
            for b in range(dim):
                M[a, b] = 0.0

        sum_n = 0.0
        sum_nf = 0.0
        for j in range(ng):
            sum_n += nj[j]
            sum_nf += nj[j] * fj[j]

        # Element-balance rows, built as in equilibrate_hp: the symmetric element-element
        # block from its upper triangle, the total-mole row as the transpose of its column.
        for i in range(Ne):
            bi = 0.0
            rj = 0.0
            for k in range(i, Ne):
                s = 0.0
                for j in range(ng):
                    s += Af[i, j] * Af[k, j] * nj[j]
                M[i, k] = s
                M[k, i] = s
            for j in range(ng):
                aij_nj = Af[i, j] * nj[j]
                bi += aij_nj
                rj += aij_nj * fj[j]
            M[i, Ne] = bi
            M[Ne, i] = bi
            b_cond = 0.0
            for c in range(Nc):
                if included[c]:
                    a_ic = Af[i, ng + c]
                    M[i, Ne + 1 + c] = a_ic
                    b_cond += a_ic * nj[ng + c]
            rhs[i] = b0[i] - (bi + b_cond) + rj

        M[Ne, Ne] = sum_n - ntot
        rhs[Ne] = ntot - sum_n + sum_nf

        # condensed equilibrium rows: g_c/RT = sum_i a_ic pi_i
        for c in range(Nc):
            r = Ne + 1 + c
            if included[c]:
                for i in range(Ne):
                    M[r, i] = Af[i, ng + c]
                rhs[r] = gRT[ng + c]
            else:
                M[r, r] = 1.0
                rhs[r] = 0.0

        for i in range(Ne):
            if not active_el[i]:
                for k in range(dim):
                    M[i, k] = 0.0
                    M[k, i] = 0.0
                M[i, i] = 1.0
                rhs[i] = 0.0

        if not lu_solve_copy(M, rhs, Mlu, piv, x):
            if n_reset >= 2:
                break
            n_reset += 1
            for j in range(ng):
                nj[j] = uniform if active_sp[j] else 0.0
            for c in range(Nc):
                nj[ng + c] = 0.0
                included[c] = False
            ntot = n_active_gas * uniform
            continue
        dln_n = x[Ne]

        # Admit an excluded condensed phase that wants to form before stepping (see equilibrate_hp).
        admitted = False
        for c in range(Nc):
            if (not included[c]) and active_sp[ng + c]:
                drive = gRT[ng + c]
                for i in range(Ne):
                    drive -= Af[i, ng + c] * x[i]
                if drive < -CONDENSED_INCLUDE_TOL:
                    seed = 0.0
                    for i in range(Ne):
                        if Af[i, ng + c] > 0.0:
                            s = 0.5 * b0[i] / Af[i, ng + c]
                            if seed == 0.0 or s < seed:
                                seed = s
                    included[c] = True
                    nj[ng + c] = seed if seed > 0.0 else 1.0e-6
                    admitted = True
        if admitted:
            continue

        conv = 0.0
        for j in range(Ns):
            dln_nj[j] = 0.0
        for j in range(ng):
            acc = dln_n - fj[j]
            for i in range(Ne):
                acc += Af[i, j] * x[i]
            dln_nj[j] = acc
            w = (nj[j] / ntot) * abs(acc)
            if w > conv:
                conv = w
        for c in range(Nc):
            if included[c] and nj[ng + c] > 0.0:
                w = abs(x[Ne + 1 + c]) / nj[ng + c]
                if w > conv:
                    conv = w

        if conv < TOL and abs(dln_n) < TOL:
            flag = 1
            break

        lam = _cea_lambda(nj, ntot, dln_nj, dln_n, 0.0)
        for j in range(ng):
            nj[j] = nj[j] * kexp(lam * dln_nj[j])
        ntot = ntot * kexp(lam * dln_n)
        for c in range(Nc):
            if included[c]:
                nj[ng + c] += lam * x[Ne + 1 + c]
                if nj[ng + c] <= 0.0:
                    nj[ng + c] = 0.0
                    included[c] = False

    ntot = 0.0
    for j in range(ng):
        ntot += nj[j]
    out[0] = ntot
    out[1] = flag
    out[2] = nit


# ---------------------------------------------------------------------------
# Sound speeds
# ---------------------------------------------------------------------------
def equilibrium_sound_speed(coeffs, Tint, Af, nj, ntot, T, p, ng, scr_in):
    """Equilibrium speed of sound [m/s] from the converged TP-sensitivity block.

    Species ``0..ng-1`` are gaseous; any condensed species (``ng..Ns-1``) are treated as
    frozen at acoustic frequency (a solid does not re-form on the wave time scale), so the
    re-equilibration sensitivity spans the gas only, while the condensed mass still loads the
    density through the gas ``ntot``.  This is an approximation for a two-phase sound speed.
    ``scr_in`` is working space of at least :func:`_sound_scratch_len` floats; anything
    shorter is ignored and the space allocated here instead.  Its working values follow the
    dtype of ``nj``, so a complex one is read off the same floats two at a time.
    """
    Ne = Af.shape[0]
    Ns = Af.shape[1]
    dim = Ne + 1
    # One working buffer, cut into the eight this routine needs, and preferably the
    # caller's.  Reaching an array is tens of nanoseconds when the kernels are compiled at
    # run time and several hundred when they are compiled ahead of it, so the count matters
    # more than the size.
    values = 3 * Ns + dim * dim + 4 * dim
    if scr_in.shape[0] >= _sound_scratch_len(Ns, Ne):
        blk = kscratch(scr_in, 0, values, nj[0])
        piv = kviewi(scr_in, 2 * values, dim)
    else:  # no space supplied; the pivots are read as whole numbers off a real buffer
        blk = kzeros(values, nj[0])
        # Named, not a temporary: the view below refers to this memory and does not
        # own it, so letting the buffer go would leave the pivots pointing at freed
        # space -- which segfaults rather than failing a test.
        pivblk = kzeros(dim, 0.0)
        piv = kviewi(pivblk, 0, dim)
    cpR = blk[0:Ns]
    hRT = blk[Ns : 2 * Ns]
    gRT = blk[2 * Ns : 3 * Ns]
    species_thermo9(coeffs, Tint, T, cpR, hRT, gRT)

    o = 3 * Ns
    Msens = kview2(blk, o, dim, dim)
    o += dim * dim
    rhsT = blk[o : o + dim]
    rhsP = blk[o + dim : o + 2 * dim]

    # The element-element block is symmetric, so only its upper triangle is formed.
    for i in range(Ne):
        for k in range(i, Ne):
            s = nj[0] * 0.0
            for j in range(ng):
                s += Af[i, j] * Af[k, j] * nj[j]
            Msens[i, k] = s
            Msens[k, i] = s
        bi = nj[0] * 0.0
        bih = nj[0] * 0.0
        for j in range(ng):
            bi += Af[i, j] * nj[j]
            bih += Af[i, j] * nj[j] * hRT[j]
        Msens[i, Ne] = bi
        Msens[Ne, i] = bi
        rhsT[i] = -bih
        rhsP[i] = bi
    Msens[Ne, Ne] = nj[0] * 0.0
    sum_nh = nj[0] * 0.0
    for j in range(ng):
        sum_nh += nj[j] * hRT[j]
    rhsT[Ne] = -sum_nh
    rhsP[Ne] = ntot

    # Decouple elements with no appreciable gas products (an inert with zero abundance, or an
    # element locked entirely in a frozen condensed phase): their sensitivity row is null ->
    # identity it, mirroring the HP compaction so the block stays non-singular.  Real moles.
    maxn = 0.0
    for j in range(ng):
        nr = kreal(nj[j])
        if nr > maxn:
            maxn = nr
    floor = 1.0e-30 * maxn
    for i in range(Ne):
        active = False
        for j in range(ng):
            if Af[i, j] != 0.0 and kreal(nj[j]) > floor:
                active = True
                break
        if not active:
            for k in range(dim):
                Msens[i, k] = nj[0] * 0.0
                Msens[k, i] = nj[0] * 0.0
            Msens[i, i] = nj[0] * 0.0 + 1.0
            rhsT[i] = nj[0] * 0.0
            rhsP[i] = nj[0] * 0.0

    # One factorization serves both right-hand sides (Msens is not needed afterwards).
    if not lu_factor(Msens, piv):
        raise LinAlgError("equilibrium sound-speed sensitivity matrix is singular")
    xT = blk[o + 2 * dim : o + 3 * dim]
    xP = blk[o + 3 * dim : o + 4 * dim]
    lu_solve(Msens, piv, rhsT, xT)
    lu_solve(Msens, piv, rhsP, xP)

    dlnn_dlnT = xT[Ne]
    dlnn_dlnP = xP[Ne]
    dVdT = 1.0 + dlnn_dlnT
    dVdP = -1.0 + dlnn_dlnP

    cp_eq = nj[0] * 0.0
    for j in range(ng):
        dln_nj_dlnT = xT[Ne] + hRT[j]
        for i in range(Ne):
            dln_nj_dlnT += Af[i, j] * xT[i]
        cp_eq += nj[j] * cpR[j] + nj[j] * dln_nj_dlnT * hRT[j]
    cp_eq *= RU

    V = RU * ntot * T / p
    Cv = cp_eq + (p * V / T) * dVdT * dVdT / dVdP
    gamma_s = cp_eq / Cv
    a2 = -(p * V) * gamma_s / dVdP
    return ksqrt(a2)


# ---------------------------------------------------------------------------
# Frozen (non-reacting) real-gas state -- the unburnt side of a flame
# ---------------------------------------------------------------------------
def frozen_sound_speed(cp, R_mix, T):
    """Speed of sound [m/s] at **frozen** composition, from ``cp``, ``R_mix`` and ``T``.

    The composition is held fixed while the wave passes, so only the thermal and mechanical
    response acts: ``c^2 = gamma R_mix T`` with ``gamma = cp / (cp - R_mix)``.  This is the
    high-frequency limit, the one a wave sees when the chemistry is slow against its period.

    It is also the exact limit of :func:`equilibrium_sound_speed`: setting every composition
    sensitivity ``dln n_j`` there to zero leaves ``dVdT = 1`` and ``dVdP = -1``, which reduces
    its result to this expression.  Both therefore treat a condensed phase the same way, the
    gas block alone carrying ``cp`` and the mole count.

    ``cp`` [J/(kg K)] and ``R_mix = R_u n_tot`` [J/(kg K)] must be referred to the same mass,
    and ``T`` is in kelvin.  The one place the frozen sound speed is formed.
    """
    return ksqrt(cp / (cp - R_mix) * R_mix * T)


def _frozen_T_real(coeffs, Tint, nj, h_target, T_init, out):
    """Solve ``Σ n_j H_j(T) = h_target`` for ``T``, into ``out[0]``; ``cp_mix(T)`` into ``out[1]``.

    The mixture heat capacity is the derivative this Newton uses, so it is already to
    hand; returning it saves the caller evaluating the polynomials a second time at the
    converged temperature.
    """
    T = T_init
    for _ in range(100):
        _mix_cp_h(coeffs, Tint, nj, T, out)
        h = RU * T * out[1]
        cp_mix = RU * out[0]
        f = h - h_target
        dT = -f / cp_mix
        if T + dT <= 0.0:
            # An overshoot past T = 0 (a pathological enthalpy datum on a wild mid-solve
            # composition) would make the next polynomial evaluation NaN and propagate
            # silently; halving toward zero keeps the iterate on the physical side.
            T = 0.5 * T
            continue
        T += dT
        if abs(dT) <= 1e-12 * T:
            break
    _mix_cp_h(coeffs, Tint, nj, T, out)  # at the converged T
    out[1] = RU * out[0]
    out[0] = T


def _attach_frozen_imag(T_r, cp_mix, iseed):
    """Splice the frozen temperature's imaginary part ``iseed / cp_mix``.

    ``iseed`` is the implicit-function seed from :func:`_frozen_comp_seed`, already carrying its
    imaginary unit, so this needs no test on the argument types.
    It is exactly zero whenever nothing was seeded, and the real temperature comes back unchanged
    and at its own dtype.
    """
    return T_r + iseed / cp_mix


def _frozen_comp_seed(coeffs, Tint, n_feed, h, T_r):
    """``i [Im(h) - Σ_k H_k(T_r) Im(n_feed_k)]`` -- the frozen temperature's IFT seed.

    Carried as the imaginary quantity itself rather than its magnitude: ``z - Re(z)`` is
    ``i Im(z)`` and is exactly zero for a real argument, so the caller can add this to the
    real temperature without first asking whether anything was seeded.
    """
    Nf = n_feed.shape[0]
    scr = kzeros(3 * Nf, 0.0)
    cpR = scr[0:Nf]
    hRT = scr[Nf : 2 * Nf]
    gRT = scr[2 * Nf : 3 * Nf]
    species_thermo9(coeffs, Tint, T_r, cpR, hRT, gRT)
    s = h - kreal(h)
    for f in range(Nf):
        Hk = RU * T_r * hRT[f]
        s = s - Hk * (n_feed[f] - kreal(n_feed[f]))
    return s


def frozen_state_from_moles_cs(feed_coeffs, feed_Tint, n_feed, h, p, T_init, st):
    """Frozen real-gas state ``(T, rho, c_frozen, ntot)`` of the unburnt mixture.

    ``n_feed`` [mol/kg] is the feed-species mole vector of the unburnt mixture --
    the forward blend ``xi @ Nfeed`` of the network's feed streams, formed by the
    caller (:func:`nefes.thermo.edge_state.eq_frozen_state`).  No element inversion
    is involved, so any mixture of co-injected fuels is representable.  Dtype-
    generic in ``(n_feed, h, p)``: complex-step seeds on the composition (carried
    in ``n_feed``) and enthalpy propagate via the temperature's implicit-function
    seed -- the lone non-smooth step is the ``h -> T`` inversion.
    """
    # Two floats past the moles: the temperature solve below is real throughout and hands
    # its pair back through them, so it needs no buffer of its own.
    Nf = n_feed.shape[0]
    n_real = kzeros(Nf + 2, 0.0)
    for k in range(Nf):
        n_real[k] = kreal(n_feed[k])
    scr_r = n_real[Nf : Nf + 2]
    _frozen_T_real(feed_coeffs, feed_Tint, n_real[0:Nf], kreal(h), T_init, scr_r)
    T_r = scr_r[0]
    cp_mix_r = scr_r[1]
    iseed = _frozen_comp_seed(feed_coeffs, feed_Tint, n_feed, h, T_r)
    T = _attach_frozen_imag(T_r, cp_mix_r, iseed)

    ntot = n_feed[0] * 0.0
    for f in range(n_feed.shape[0]):
        ntot += n_feed[f]
    R_mix = RU * ntot
    rho = p / (R_mix * T)
    # This one is at the state's dtype, so it uses the tail of the slot.
    scr = st[4:8]
    _mix_cp_h(feed_coeffs, feed_Tint, n_feed, T, scr)
    cp_c = RU * scr[0]
    c = frozen_sound_speed(cp_c, R_mix, T)
    st[0] = T
    st[1] = rho
    st[2] = c
    st[3] = ntot


# See :func:`nefes._backend.jit_kernels`.  ``_attach_equil_imag`` is deliberately absent:
# it is the base of a numba specialization, and decorating it would conceal that
# registration behind a dispatcher, leaving numba to compile a body whose two branches
# return different types.
jit_kernels(
    __name__,
    (
        "species_thermo9",
        "_mix_cp_h",
        "_cea_lambda",
        "_hp_scratch_len",
        "_sens_scratch_len",
        "_cs_scratch_len",
        "_sound_scratch_len",
        "equil_scratch_len",
        "equilibrate_hp",
        "_equil_sens",
        "_attach_equil_imag",
        "equilibrate_hp_cs",
        "equil_state_cs",
        "equilibrate_tp",
        "equilibrium_sound_speed",
        "frozen_sound_speed",
        "_frozen_T_real",
        "_attach_frozen_imag",
        "_frozen_comp_seed",
        "frozen_state_from_moles_cs",
    ),
)


if cython.compiled:
    # ``RU`` is a C constant when compiled, and a C constant cannot be read from outside
    # the module.  Publishing it again keeps it importable, as it is elsewhere.
    globals()["RU"] = RU
