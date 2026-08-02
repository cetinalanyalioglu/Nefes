"""Nefes -- NEtwork solver for Flow, Eigenmodes, and Stability.

Nefes (Turkish for "breath") models a fluid system as a directed graph and solves
for the steady mean flow and the linear perturbation behavior around it (two
acoustic characteristics plus the entropy wave), without resolving the full 3-D
field.  Reacting flows and their thermoacoustics are among the target applications.

State belongs on edges ``(mdot, p, h_t)``; equations belong on nodes (elements)
plus one transport equation per edge, giving a square ``3E`` system that is
invariant to the choice of edge directions.  All residual math is smooth and
complex-step-safe; the Jacobian is obtained by complex-step differentiation and
doubles as the zero-frequency perturbation operator.

The common workflow is reachable from this top-level namespace: build a
:class:`Network` from element factories in :data:`cat`, choose a gas model with
:func:`perfect_gas` or :func:`equilibrium`, and :meth:`Network.solve` it.  From here one
can also sweep with :func:`parameter_study`, set acoustic terminations with
:class:`PerturbationBC`, and load or save cases with :func:`load_case` /
:func:`save_case`.  The acoustic analyses
(``eigenmodes``, ``forced_response``, ...) belong in :mod:`nefes.perturbation`.

The kernels underneath run on one of three interchangeable backends -- compiled at
run time by numba, compiled ahead of time by Cython, or plain Python -- reported by
:func:`backend` and selected with the ``NEFES_BACKEND`` environment variable.  They
differ only in speed: every backend solves the same equations to the same answer.
"""

__version__ = "0.1.0"

from ._backend import backend, backend_report
from .config import config
from .elements import catalog as cat
from .io import load_case, load_solution, save_case, save_solution
from .perturbation import PerturbationBC
from .shell import Network, Solution, StudyResult, parameter_study
from .thermo.configure import equilibrium, perfect_gas

__all__ = [
    "Network",
    "Solution",
    "parameter_study",
    "StudyResult",
    "load_case",
    "load_solution",
    "save_case",
    "save_solution",
    "cat",
    "perfect_gas",
    "equilibrium",
    "PerturbationBC",
    "config",
    "backend",
    "backend_report",
]
