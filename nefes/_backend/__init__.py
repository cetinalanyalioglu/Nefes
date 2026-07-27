"""Which implementation of the compiled kernels a session runs on.

One set of kernel sources serves three backends, and this module decides which of
them is in play before any kernel is imported:

* ``numba`` -- the sources are compiled at run time by numba.  The default, and
  what every install has always used.
* ``accel`` -- the same sources, compiled ahead of time by Cython and imported
  from the built extension modules.  Needed where no compiler exists at run time
  (a browser), and it removes the just-in-time warm-up on a first solve.
* ``python`` -- the sources run as plain Python.  Far slower, but it needs no
  compiler at all, it is what a debugger can step through, and it is the
  reference the other two are checked against.

The backend follows the ``NEFES_BACKEND`` environment variable, whose default
``auto`` takes the fastest one available.  Naming a backend that is not installed
is an error rather than a silent downgrade, so a run never quietly loses the
performance it was asked for.

The kernels take their ``njit`` from here rather than from numba directly.  Under
the numba backend it *is* numba's; under the other two it is a no-op, because
those backends are either already compiled or deliberately not compiling.

Examples
--------
Report what is running, and force the plain-Python reference::

    >>> import nefes
    >>> nefes.backend()                                   # doctest: +SKIP
    'numba'
    >>> import os; os.environ["NEFES_BACKEND"] = "python"  # before importing nefes

Public: :data:`BACKEND`, :func:`backend`, :func:`available`, :func:`njit`.
"""

import os
import warnings

__all__ = ["BACKEND", "backend", "available", "njit"]

# Backend names, fastest first: ``auto`` walks this order and takes the first that is
# installed.  ``python`` is always available, so the walk always terminates.
_ORDER = ("accel", "numba", "python")
_VALID = _ORDER + ("auto",)


def _accel_available() -> bool:
    """Whether the ahead-of-time compiled kernels were built into this install.

    Located on disk rather than by importing: this runs while ``nefes._backend`` is
    still initializing, and importing anything under ``nefes`` here would re-enter the
    package before the kernels have a ``njit`` to bind.
    """
    marker = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "_accel", "__init__.py")
    return os.path.isfile(marker)


def _numba_available() -> bool:
    """Whether numba can be imported (it is an ordinary install dependency)."""
    try:
        import numba  # noqa: F401
    except ImportError:
        return False
    return True


_AVAILABLE = {"accel": _accel_available, "numba": _numba_available, "python": lambda: True}


def available() -> tuple:
    """Backends this install can actually run, fastest first.

    Returns
    -------
    tuple of str
        A subset of ``("accel", "numba", "python")``.

    Examples
    --------
    >>> from nefes._backend import available
    >>> "python" in available()
    True
    """
    return tuple(name for name in _ORDER if _AVAILABLE[name]())


def _resolve() -> str:
    """Pick the backend for this session from ``NEFES_BACKEND`` and what is installed."""
    want = os.environ.get("NEFES_BACKEND", "auto").strip().lower() or "auto"
    if want not in _VALID:
        raise ValueError(f"NEFES_BACKEND must be one of {_VALID}, got {want!r}")
    if want != "auto":
        if not _AVAILABLE[want]():
            raise ImportError(
                f"NEFES_BACKEND={want!r} was requested but that backend is not installed "
                f"(available: {', '.join(available())}). "
                + (
                    "Build the compiled kernels with NEFES_BUILD_ACCEL=1 pip install -e ."
                    if want == "accel"
                    else "Install numba, or use NEFES_BACKEND=python."
                )
            )
        return want
    chosen = available()[0]
    if chosen == "python":
        warnings.warn(
            "running the kernels as plain Python: no compiled backend is installed, so solves "
            "will be orders of magnitude slower. Install numba, or build the compiled kernels "
            "with NEFES_BUILD_ACCEL=1 pip install -e .",
            RuntimeWarning,
            stacklevel=2,
        )
    return chosen


BACKEND = _resolve()


def backend() -> str:
    """The backend this session resolved to.

    Returns
    -------
    str
        ``"accel"``, ``"numba"`` or ``"python"``.
    """
    return BACKEND


def _no_jit(*args, **kwargs):
    """Stand in for ``numba.njit`` where nothing is compiled at run time.

    Accepts the bare and the called decorator forms, and ignores every option, so a
    kernel's ``@njit(cache=True)`` reads the same whichever backend is active.
    """
    if len(args) == 1 and not kwargs and callable(args[0]):
        return args[0]

    def wrap(fn):
        return fn

    return wrap


if BACKEND == "numba":
    from numba import njit
else:
    njit = _no_jit
