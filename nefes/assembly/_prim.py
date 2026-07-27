"""Elementary math the kernels call, in the form the interpreted backends need.

The kernels are dtype-generic: the same body evaluates a real residual and carries a
complex-step seed.  Numpy gives that for free -- ``np.sqrt`` dispatches on the argument
-- so on the numba and plain-Python backends these are one-line wrappers and the backend
compiles them along with everything else.

C has no such dispatch, so the ahead-of-time build cannot use this file: it takes the
same names from ``_prim.pxd``, where each is a fused-type inline function resolving to
``sqrt`` or ``csqrt`` at compile time.  That header and this module are the *only* place
the two spellings exist; every kernel body above them is shared, and calls these by name.

Public: :func:`ksqrt`.
"""

import numpy as np

from .._backend import jit_kernels

__all__ = ["ksqrt"]


def ksqrt(z):
    """Square root of a real or complex argument.

    Parameters
    ----------
    z : float or complex
        Radicand.  Every caller in this package guarantees it is strictly positive on
        the real axis, so the complex branch never approaches the cut on ``(-inf, 0]``
        and the complex-step derivative through it stays exact.

    Returns
    -------
    float or complex
        ``sqrt(z)``, at the dtype of ``z``.
    """
    return np.sqrt(z)


# Compiled with the kernels that call it, so a caller reaches a dispatcher rather than
# an interpreted function (see :func:`nefes._backend.jit_kernels`).
jit_kernels(__name__, ("ksqrt",))
