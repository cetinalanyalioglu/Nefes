"""Shared helper for the kernel complex-step probes.

A probe seeds one input of a kernel and reads the derivative off the imaginary part of
the result.  Written the obvious way that leaves the other inputs real, which numba
accepts -- it unifies the call and compiles the wider specialization itself.  The
ahead-of-time compiled kernels cannot: each of their generic specializations is chosen
per call, and one call cannot mix a real and a complex argument.

Promoting every argument, with a zero imaginary part on the unseeded ones, is exactly
what numba was doing implicitly.  The derivative read back is unchanged, and the probe
then reads alike on every backend.
"""

import numpy as np

CS_H = 1e-30  # complex-step perturbation, as the assembly uses

__all__ = ["CS_H", "seed"]


def seed(args, k):
    """Arguments for a complex step on input ``k``, every one promoted to complex.

    Parameters
    ----------
    args : sequence of float
        The real arguments of the call, in order.
    k : int
        Index of the argument to seed.

    Returns
    -------
    list of complex
        ``args`` as complex values, with ``CS_H`` on the imaginary part of entry ``k``.

    Examples
    --------
    Differentiate a three-argument kernel with respect to its second input::

        d = f(*seed((a, b, eps), 1)).imag / CS_H
    """
    return [complex(v, CS_H if i == k else 0.0) for i, v in enumerate(args)]


def state_of(producer, *args):
    """A state producer's ``(T, rho, c, W)`` as an array, for tests that want the values.

    The producers write into space their caller owns rather than returning a tuple --
    they run for every edge of every residual evaluation, where a tuple is a Python
    object built and thrown away.  A test is not that caller, so this makes the buffer,
    at whichever dtype the arguments carry.
    """
    seeded = any(isinstance(a, complex) or (hasattr(a, "dtype") and np.iscomplexobj(a)) for a in args)
    st = np.zeros(8, dtype=np.complex128 if seeded else np.float64)
    producer(*args, st)
    return st[:4]
