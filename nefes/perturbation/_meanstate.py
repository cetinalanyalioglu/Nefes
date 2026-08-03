"""Let the perturbation entry points take a solved ``Solution`` in place of the
low-level ``(problem, mean state)`` pair.

The perturbation routines operate on a compiled problem and a converged mean-flow
state vector.  A user working through the :class:`nefes.Network` / :class:`nefes.Solution`
front door holds a ``Solution``, not that pair, so the :func:`accepts_solution` decorator
lets every routine accept the ``Solution`` directly and unpack it internally.

This module exports :func:`accepts_solution`.
"""

from __future__ import annotations

import functools
import inspect
import math
from typing import Callable


def _is_solution(obj) -> bool:
    """True when ``obj`` stands in for a ``(problem, mean state)`` pair.

    A :class:`nefes.Solution` presents both the compiled problem (``.problem``) and the
    converged mean state (``.x``); a ``CompiledProblem`` presents neither.  Testing for the
    two attributes distinguishes them without importing the shell layer, which would be a
    circular import.
    """
    return hasattr(obj, "problem") and hasattr(obj, "x")


def _carries_eps(fn: Callable) -> bool:
    """Whether ``fn`` takes the smoothing width, so a solution's own width can be handed to it.

    Several wrapped routines (terminal discovery, the preconditions check) read only the mean
    state and never linearize, so they have no such parameter.  A routine that collects free
    keywords counts as taking it, since those wrap one that does.
    """
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):  # pragma: no cover -- a callable that hides its signature
        return False
    return "eps" in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def accepts_solution(fn: Callable) -> Callable:
    """Wrap ``fn(prob, x_bar, ...)`` so its first argument may instead be a ``Solution``.

    A solved :class:`nefes.Solution` passed as the first argument is expanded to
    ``fn(sol.problem, sol.x, ...)``; a ``CompiledProblem`` with an explicit mean state is
    forwarded unchanged.  Pass either the solution or the ``(problem, mean state)`` pair,
    never both.

    The solution also carries the smoothing width its state converged at, and a routine that
    linearizes there is handed that width unless the caller named one.  A state satisfies the
    equations only at its own width, so this is what keeps the linearization and the mean flow
    describing the same network.  A state restored from a case file records no width, and then
    the routine falls back to its own default.

    Parameters
    ----------
    fn : callable
        A perturbation routine whose first two positional arguments are the compiled
        problem and the mean-flow state.

    Returns
    -------
    callable
        The wrapped routine, additionally accepting a ``Solution`` as its first argument.
    """
    takes_eps = _carries_eps(fn)

    @functools.wraps(fn)
    def wrapper(state, *args, **kwargs):
        if _is_solution(state):
            if takes_eps and kwargs.get("eps") is None:
                eps = getattr(state, "eps", None)
                if eps is not None and math.isfinite(float(eps)):
                    kwargs["eps"] = float(eps)
            return fn(state.problem, state.x, *args, **kwargs)
        return fn(state, *args, **kwargs)

    return wrapper
