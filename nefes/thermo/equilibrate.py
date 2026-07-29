"""Public chemical-equilibrium entry points over the compiled kernel.

Element-potential (Lagrange-multiplier / CEA-style) equilibrium: the unknowns are element
potentials plus species moles, with element conservation as the constraint. HP (enthalpy,
pressure) and TP (temperature, pressure) solves are provided, each returning an
:class:`EquilibriumResult` with the derived mixture properties and both frozen and
equilibrium sound speeds.

These are thin wrappers over the single compiled engine in :mod:`nefes.thermo.kernel`
(``equilibrate_hp_cs`` / ``equilibrate_tp`` / ``equilibrium_sound_speed``); the network
solver calls the same kernel through :mod:`nefes.thermo.edge_state`.

Differentiation contract: the HP solve converges on the real parts, then splices the
imaginary part through the converged reduced matrix by the implicit-function theorem, so a
complex-step perturbation on ``h`` or ``p`` propagates exact derivatives. The TP path is
real-valued.

Algorithm reference: Gordon & McBride, "Computer Program for Calculation of Complex
Chemical Equilibrium Compositions and Applications", NASA RP-1311 (1994), Sections 2-3.

Public: :class:`EquilibriumResult`, :func:`equilibrate_HP`, :func:`equilibrate_TP`,
:func:`elemental_abundance`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .kernel import equilibrate_hp_cs, equilibrate_tp, equilibrium_sound_speed
from .properties import mixture_properties

__all__ = ["EquilibriumResult", "equilibrate_TP", "equilibrate_HP", "elemental_abundance"]

# The public entry points hand the kernels no working space of their own: each of these is
# one solve rather than the thousands an assembly pass makes, where owning the space is what
# keeps the arrays from costing more than the arithmetic in them.
_NO_SCRATCH = np.zeros(0)


@dataclass
class EquilibriumResult:
    """Outcome of an equilibrium solve."""

    T: float
    p: float
    Y: np.ndarray  # mass fractions (full mechanism ordering)
    X: np.ndarray  # mole fractions
    n: np.ndarray  # moles per kg of mixture [mol/kg]
    rho: float
    properties: object  # MixtureState, including a_equilibrium
    iterations: int
    converged: bool

    @property
    def a_equilibrium(self):
        return self.properties.a_equilibrium

    @property
    def a_frozen(self):
        return self.properties.a_frozen


def elemental_abundance(lib, Z_elem):
    """Convert elemental *mass fractions* to gram-atoms per kg, ``b``.

    ``Z_elem`` may be a dict ``{element: mass_fraction}`` or an array aligned to
    ``lib.elements``.  Returns ``b`` with ``b[i] = Z_i / W_element_i``.
    """
    if isinstance(Z_elem, dict):
        Z = np.array([Z_elem.get(e, 0.0) for e in lib.elements])
    else:
        Z = np.asarray(Z_elem)
    return Z / lib.element_weights


def _product_subset(lib):
    """Product arrays ``(prod_idx, coeffs, Tint, Af, ng)`` the kernel solves over.

    Gaseous products are ordered first (count ``ng``), then any condensed products (a high-
    temperature phase such as graphite).  Condensed *feed* species (e.g. a liquid fuel) carry
    their atoms into ``b`` but are not products.  Mirrors the product slicing in
    :func:`nefes.thermo.edge_state.pack_equilibrium`.
    """
    coeffs, Tint = lib.nasa9_arrays()
    A = np.ascontiguousarray(lib.element_matrix, dtype=np.float64)
    ns = lib.n_species
    prod_mask = np.asarray(getattr(lib, "product_mask", np.ones(ns, bool)), dtype=bool)
    phase = np.asarray(getattr(lib, "species_phase", np.zeros(ns, dtype=np.int64)), dtype=np.int64)
    gas_prod = [j for j in range(ns) if prod_mask[j] and phase[j] == 0]
    cond_prod = [j for j in range(ns) if prod_mask[j] and phase[j] != 0]
    prod_idx = np.array(gas_prod + cond_prod, dtype=np.int64)
    ng = len(gas_prod)
    prod_coeffs = np.ascontiguousarray(coeffs[prod_idx], dtype=np.float64)
    prod_Tint = np.ascontiguousarray(Tint[prod_idx], dtype=np.float64)
    prod_A = np.ascontiguousarray(A[:, prod_idx], dtype=np.float64)
    return prod_idx, prod_coeffs, prod_Tint, prod_A, ng


def _finalize(lib, prod_idx, coeffs, Tint, Af, nj_prod, ntot, T, p, ng, iterations, converged):
    """Assemble an :class:`EquilibriumResult` from the kernel's product-space solution."""
    n_full = np.zeros(lib.n_species, dtype=nj_prod.dtype)
    n_full[prod_idx] = nj_prod
    mass = n_full * lib.molar_masses
    Y = mass / np.sum(mass)
    props = mixture_properties(lib, Y, T, p)
    # Called once per public equilibrium, not per edge per Newton step, so it takes no
    # caller-owned working space and allocates its own.
    props.a_equilibrium = equilibrium_sound_speed(coeffs, Tint, Af, nj_prod, ntot, T, p, ng, _NO_SCRATCH)
    return EquilibriumResult(
        T=T,
        p=p,
        Y=Y,
        X=props.X,
        n=n_full,
        rho=props.rho,
        properties=props,
        iterations=iterations,
        converged=converged,
    )


def _cold_start(b0, Np, ng):
    """Gas products at the uniform gram-atom guess, condensed products absent (real float64)."""
    nj = np.full(Np, float(np.sum(np.real(b0))) / (2.0 * ng))
    nj[ng:] = 0.0
    return nj


def equilibrate_HP(lib, Z_elem, h, p, T_guess=2000.0):
    """Constant-enthalpy, constant-pressure (HP) chemical equilibrium.

    Given the elemental composition, the mixture specific enthalpy and the pressure, solve
    for the equilibrium temperature, density, and species composition. Complex-step in ``h``
    or ``p`` propagates exact derivatives (the imaginary part is spliced through the
    converged reduced system by the implicit-function theorem).

    Parameters
    ----------
    lib : SpeciesSet or Mechanism
        The species data (NASA polynomials and the element matrix).
    Z_elem : dict or numpy.ndarray
        Elemental *mass* fractions, either ``{element: fraction}`` or an array aligned to
        ``lib.elements``. May be complex for a complex-step through the composition.
    h : float or complex
        Mixture specific enthalpy [J/kg] (absolute, formation-inclusive datum).
    p : float or complex
        Pressure [Pa].
    T_guess : float, optional
        Initial temperature [K] for the Newton iteration (default 2000 K).

    Returns
    -------
    EquilibriumResult
        The converged temperature, density, mass/mole fractions, moles, and the derived
        :class:`MixtureState` (including the frozen and equilibrium sound speeds).
    """
    prod_idx, coeffs, Tint, Af, ng = _product_subset(lib)
    b0 = elemental_abundance(lib, Z_elem)
    nj_init = _cold_start(b0, prod_idx.size, ng)

    if np.iscomplexobj(b0) or isinstance(h, complex) or isinstance(p, complex):
        b0 = np.asarray(b0, dtype=np.complex128)
        # nj_init stays real: it is only a starting guess, and the solve reads its real
        # part regardless -- the seed it carries is on (b0, h, p).
        h = complex(h)
        p = complex(p)
    else:
        b0 = np.ascontiguousarray(b0, dtype=np.float64)

    # The solve writes into space its caller owns, which on this path is one array made
    # here: this is the one call a user makes rather than one of the tens of thousands an
    # assembly pass makes, so the allocation does not signify.
    nj_prod = np.zeros(prod_idx.size, dtype=b0.dtype)
    state = np.zeros(8, dtype=b0.dtype)
    equilibrate_hp_cs(coeffs, Tint, Af, b0, h, p, lib.P_ref, float(T_guess), ng, nj_init, _NO_SCRATCH, nj_prod, state)
    T, ntot = state[0], state[1]
    flag, nit = int(state[2].real), int(state[3].real)
    return _finalize(lib, prod_idx, coeffs, Tint, Af, nj_prod, ntot, T, p, ng, nit, flag == 1)


def equilibrate_TP(lib, Z_elem, T, p):
    """Constant-temperature, constant-pressure (TP) chemical equilibrium.

    The fixed-temperature companion of :func:`equilibrate_HP`: the element potentials and
    species moles are solved at the prescribed ``T``. Real-valued (the TP path is not
    complex-stepped).

    Parameters
    ----------
    lib : SpeciesSet or Mechanism
        The species data (NASA polynomials and the element matrix).
    Z_elem : dict or numpy.ndarray
        Elemental *mass* fractions, either ``{element: fraction}`` or an array aligned to
        ``lib.elements``.
    T : float
        Temperature [K].
    p : float
        Pressure [Pa].

    Returns
    -------
    EquilibriumResult
        The equilibrium density, mass/mole fractions, moles, and the derived
        :class:`MixtureState` (including the frozen and equilibrium sound speeds) at ``T``.
    """
    prod_idx, coeffs, Tint, Af, ng = _product_subset(lib)
    b0 = np.ascontiguousarray(np.real(elemental_abundance(lib, Z_elem)), dtype=np.float64)
    nj = _cold_start(b0, prod_idx.size, ng)
    Tr, pr = float(np.real(T)), float(np.real(p))
    # The kernel writes into space this caller owns; the tuple, where one is wanted,
    # is made here -- this module is ordinary Python and is the boundary itself.
    report = np.zeros(3)
    equilibrate_tp(coeffs, Tint, Af, b0, Tr, pr, lib.P_ref, ng, nj, report)
    ntot, flag, nit = report[0], int(report[1]), int(report[2])
    return _finalize(lib, prod_idx, coeffs, Tint, Af, nj, ntot, Tr, pr, ng, nit, flag == 1)
