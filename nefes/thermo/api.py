"""Thermo boundary: the single gateway through which all gas models are reached.

The gas model is selected by an integer ``model_id``, so the registry, assembly
kernel, and solver never see the gas model.  Two entry points share that dispatch:

* :func:`thermo_update` fills the band-2 fields ``(T, rho, c, W)`` in place from a
  thermodynamic point ``(Z_el, h, p)`` -- ``Z_el`` being the transported
  composition vector (the feed-stream mixture fractions ``xi`` for a reacting gas).
* :func:`thermo_state` returns the same ``(T, rho, c, W)`` as a scalar tuple on the
  hot recover path, and :func:`thermo_total_pressure` maps a Mach number to the
  isentropic total pressure.

Derived quantities beyond band-2 (mixture molar mass, specific heat, caloric
derivatives) are formed downstream from the recovered state in
:mod:`nefes.assembly.recover`, not here.
"""

import cython

from .._backend import jit_kernels
from .edge_state import eq_frozen_state, eq_kernel_state, eq_kernel_state_warm, eq_total_pressure
from .perfect_gas import pg_state, pg_total_pressure, pg_update

if not cython.compiled:  # a compiled build cimports it instead
    from ..assembly._prim import kzeros

# --- model ids -------------------------------------------------------------
PERFECT_GAS = 0  # The standard perfect gas model
EQ_KERNEL = 1  # element-potential HP equilibrium (burnt side)
EQ_TABLE = 2  # reserved: precomputed equilibrium table
EQ_FROZEN = 3  # frozen real-gas of the reactant composition (unburnt side)
EQ_MARKER = 4  # burnt-marker-gated blend of EQ_FROZEN (b=0) and EQ_KERNEL (b=1)

# --- evaluation modes (how much of `out` to fill) --------------------------
MODE_STATE = 0  # T, rho, c, W
MODE_SPECIES = 1  # + species mass fractions (reactive, later)
MODE_RATES = 2  # + net production rates (reactive, later)

# --- band-2 output slot layout (what thermo_update writes) -----------------
T_OUT = 0
RHO_OUT = 1
C_OUT = 2
W_OUT = 3
N_THERMO_OUT = 4


def _packed(Z_el):
    """``Z_el`` in the packed form the reacting legs read.

    The composition reaches this boundary as a column of the solve state, whose entries are
    a row apart, and every reacting leg walks it as a run.  The copy is one per call on a
    vector as long as the element count, and no reacting path below reaches it twice.
    """
    n = Z_el.shape[0]
    Z = kzeros(n, Z_el[0])
    for i in range(n):
        Z[i] = Z_el[i]
    return Z


def thermo_update(model_id, tf, ti, Z_el, h, p, mode, out):
    """Fill ``out`` with band-2 thermo fields for the selected model."""
    if model_id == PERFECT_GAS:
        pg_update(tf, ti, Z_el, h, p, mode, out)
    else:
        raise ValueError("unknown thermo model_id")


def thermo_state(model_id, tf, ti, Z_el, h, p, st):
    """Write scalar ``(T, rho, c, W)`` for a thermodynamic point into ``st`` (hot path)."""
    if model_id == PERFECT_GAS:
        pg_state(tf, h, p, st)
    elif model_id == EQ_KERNEL:
        eq_kernel_state(tf, ti, _packed(Z_el), h, p, st)
    elif model_id == EQ_FROZEN:
        eq_frozen_state(tf, ti, _packed(Z_el), h, p, st)
    else:
        raise ValueError("unknown thermo model_id")


def thermo_state_warm(model_id, tf, ti, Z_el, h, p, cache, st):
    """:func:`thermo_state`, seeding the equilibrium from a per-edge ``cache``.

    Same result as :func:`thermo_state` -- the equilibrium is unique, so ``cache`` only
    supplies the starting iterate.  A caller holding an edge's converged composition and
    temperature (the layout :func:`nefes.assembly.assemble._warm_cache` allocates) saves
    the cold Newton steps, which is worth the most on a large product slate.  A cache of
    the wrong width, or none, falls back to the cold guess.

    See also
    --------
    thermo_state : the same states without a warm start.
    """
    if model_id == PERFECT_GAS:
        pg_state(tf, h, p, st)
    elif model_id == EQ_KERNEL:
        eq_kernel_state_warm(tf, ti, _packed(Z_el), h, p, cache, st)
    elif model_id == EQ_FROZEN:
        eq_frozen_state(tf, ti, _packed(Z_el), h, p, st)
    else:
        raise ValueError("unknown thermo model_id")


def thermo_total_pressure(model_id, tf, M, p, T, c, W):
    """Return isentropic total pressure from static pressure and Mach number.

    Parameters
    ----------
    model_id : int
        Gas-model selector.
    tf : numpy.ndarray
        Packed model data (the perfect gas reads ``gamma`` from it).
    M : float or complex
        Local Mach number.
    p : float or complex
        Static pressure [Pa].
    T, c, W : float or complex
        Recovered band-2 temperature [K], sound speed [m/s] and molar mass
        [kg/mol]; a variable-gamma gas (equilibrium/frozen) forms ``gamma`` from
        them.  The perfect gas ignores them and uses its constant-gamma closed
        form, so its result is unchanged.

    Returns
    -------
    float or complex
        Total pressure [Pa].
    """
    if model_id == PERFECT_GAS:
        return pg_total_pressure(tf, M, p)
    if model_id == EQ_KERNEL or model_id == EQ_FROZEN or model_id == EQ_MARKER:
        # variable-gamma isentropic relation from the (blended, for EQ_MARKER) band-2 fields
        return eq_total_pressure(M, p, T, c, W)
    raise ValueError("unknown thermo model_id")


# See :func:`nefes._backend.jit_kernels`.
jit_kernels(
    __name__,
    ("_packed", "thermo_update", "thermo_state", "thermo_state_warm", "thermo_total_pressure"),
)


if cython.compiled:
    # C constants cannot be read from outside the module, and these are the model
    # vocabulary -- named in model files, in the catalog and by anyone building a network.
    for _name, _value in (
        ("PERFECT_GAS", PERFECT_GAS),
        ("EQ_KERNEL", EQ_KERNEL),
        ("EQ_TABLE", EQ_TABLE),
        ("EQ_FROZEN", EQ_FROZEN),
        ("EQ_MARKER", EQ_MARKER),
    ):
        globals()[_name] = _value
