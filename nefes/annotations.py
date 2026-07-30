"""Shared type aliases, so the same idea is written the same way everywhere.

A network's public surface keeps saying the same few things: a composition, which units it
is given in, an axial profile that may be a table or a function, a quantity that may be a
number or a frequency-dependent response.  Naming each once here keeps the annotations on
:mod:`nefes.elements.catalog`, :mod:`nefes.shell` and :mod:`nefes.perturbation` agreeing
with each other, and gives a reader one place to look up what a parameter will accept.

Exports the aliases below; nothing here runs at solve time.

Notes
-----
Kernels are deliberately absent.
They are generic over real and complex arguments, since the Jacobian comes from a complex step,
so a routine annotated ``float`` would be wrong on exactly the pass that matters.
Their types are declared in the ``.pxd`` files the ahead-of-time build reads, not in Python.
"""

from typing import Callable, Literal, Mapping, Sequence, Tuple, Union

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "Array",
    "ArrayLike",
    "AreaProfile",
    "Basis",
    "Coefficient",
    "ComplexArray",
    "Composition",
    "EdgeArea",
    "ElementRef",
    "Frequencies",
    "FrequencyTable",
    "PipeFormulation",
    "Quantity",
    "Response",
    "Scalar",
]

#: A real number a user may give as an int; everything numeric is stored as a float.
Scalar = float

#: A value that may cross a routine on either solve.  The Jacobian comes from a complex step,
#: so the same code runs on a real state and on the complex one a derivative column carries:
#: anything a perturbed state reaches is this, never ``float``, and writing ``float`` there
#: would be wrong on exactly the pass the derivative depends on.
Quantity = Union[float, complex, np.ndarray]

#: A real array the package returns: always ``float64``, never a nested list.
Array = NDArray[np.float64]

#: A complex array the package returns, as the perturbation layer works in.
ComplexArray = NDArray[np.complex128]

#: Frequencies in Hz, in the order a sweep visits them.
Frequencies = ArrayLike

#: Which units a composition is stated in.  Mole and mass fractions of the same mixture are
#: different numbers, so nothing infers this: every routine taking a composition takes it too.
Basis = Literal["mole", "mass"]

#: A mixture, either named by species (``{"CH4": 1.0, "O2": 2.0}``, normalized on read) or
#: given as a bare vector over the network's species set, in the order that set declares.
Composition = Union[Mapping[str, float], ArrayLike]

#: A duct's area along its axis: ``(x, A)`` pairs in metres and square metres, or a callable
#: ``A(x)`` sampled at the stations the discretization chooses.
AreaProfile = Union[Sequence[Tuple[float, float]], Callable[[float], float]]

#: An internal edge's area inside a composite element.  A number fixes it; a callable
#: ``f(a_up, a_down)`` sizes it from the areas of the edges the composite is wired between,
#: which is what lets a recipe be written once and used at any scale.
EdgeArea = Union[float, Callable[[float, float], float]]

#: How an element is named when asking a network about it: its node index, or its display
#: name.  Names are unique within a network, so the two always resolve to the same element.
ElementRef = Union[int, str]

#: Which momentum closure a discretized pipe uses.
PipeFormulation = Literal["darcy-weisbach", "momentum"]

#: A frequency response: a constant, or a function of angular frequency continued off the
#: real axis (an eigenvalue search evaluates it at complex ``omega``).
Response = Union[complex, Callable[[complex], complex]]

#: A measured response: matching arrays of frequency in Hz and value.  Read by interpolation
#: along the real axis, so it does not continue off it and an eigenvalue search cannot use it
#: -- fit it first (``fit_impulse_response`` for a termination whose reflection decays to zero,
#: ``rational_fit`` for a resonant one).
FrequencyTable = Tuple[ArrayLike, ArrayLike]

#: What a boundary coefficient may be given as: a constant, a function of frequency, or a
#: measured table.  ``None`` is the coefficient being absent, which reads as zero.
Coefficient = Union[complex, Callable[[complex], complex], FrequencyTable, None]
