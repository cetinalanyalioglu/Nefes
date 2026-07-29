"""Build hook for the optional ahead-of-time compiled kernels.

``pip install nefes`` needs no compiler and builds nothing: the kernels run under numba,
as they always have.  Setting ``NEFES_BUILD_ACCEL=1`` additionally compiles them with
Cython into ``nefes/_accel/``, which the package then prefers::

    NEFES_BUILD_ACCEL=1 pip install -e .

The compiled modules land in a parallel package rather than beside their sources, so a
built install can still be run on any backend -- selected with ``NEFES_BACKEND`` -- and
the three can be compared against each other.  Which modules are compiled is listed in
``ACCEL_MODULES``; each is a shared source that also runs under numba and as plain
Python, so the list only ever affects speed.

The browser build is this same path under Pyodide's cross-compiler::

    NEFES_BUILD_ACCEL=1 pyodide build

Note that ``-ffast-math`` must never be added here.  It implies flush-to-zero, which
would erase the 1e-30 imaginary part the complex-step Jacobian is carried in.
"""

import os
import shutil
from pathlib import Path

from setuptools import setup

HERE = Path(__file__).parent
ACCEL_DIR = HERE / "nefes" / "_accel"


def _kernel_inventory():
    """The kernel modules, read from the package's own list without importing it."""
    ns = {}
    exec((HERE / "nefes" / "_backend" / "_kernel_modules.py").read_text(), ns)
    return ns["KERNEL_MODULES"]


# Every kernel module that has a declaration file beside it is ready to compile; the rest
# are not ported yet.  Deriving the build list this way rather than repeating it means the
# build and the coverage report cannot drift apart -- adding a .pxd is what ports a module.
ACCEL_MODULES = [m for m in _kernel_inventory() if (HERE / "nefes" / f"{m.replace('.', '/')}.pxd").exists()]

# -O3 over the default -O2; no fast-math (see the module docstring).
#
# The instruction set is the baseline one, which is what a wheel that has to run on any
# machine can assume: no AVX, and so no fused multiply-add.  numba has no such constraint --
# it compiles for the processor it finds -- and on a polynomial-heavy kernel that is worth a
# few percent.  ``NEFES_ACCEL_MARCH`` hands the build a target when the result is only ever
# going to run where it was built, which is what an editable install is::
#
#     NEFES_ACCEL_MARCH=native NEFES_BUILD_ACCEL=1 pip install -e .
#
# Never set it for a wheel anyone else will install: the binary then crashes on a processor
# without the instructions rather than running slower.
COMPILE_ARGS = ["-O3"]
_MARCH = os.environ.get("NEFES_ACCEL_MARCH", "").strip()
if _MARCH:
    COMPILE_ARGS.append(f"-march={_MARCH}")
DIRECTIVES = {
    "language_level": "3",
    "boundscheck": False,
    "wraparound": False,
    "cdivision": True,
    "initializedcheck": False,
}


def _accel_extensions():
    """Mirror each shared source into ``nefes/_accel`` and return its Extension."""
    from setuptools import Extension

    ACCEL_DIR.mkdir(parents=True, exist_ok=True)
    (ACCEL_DIR / "__init__.py").write_text(
        '"""Ahead-of-time compiled kernels, built by NEFES_BUILD_ACCEL=1.\n\n'
        "Generated: do not edit.  Each module here is compiled from the identically named\n"
        "source under ``nefes`` and is imported in its place when the accel backend is\n"
        'selected (see :mod:`nefes._backend`).\n"""\n\n'
        f"MODULES = {ACCEL_MODULES!r}\n"
    )

    exts = []
    for dotted in ACCEL_MODULES:
        rel = dotted.replace(".", "/")
        src = HERE / "nefes" / f"{rel}.py"
        pxd = HERE / "nefes" / f"{rel}.pxd"
        dst_dir = ACCEL_DIR / Path(rel).parent
        dst_dir.mkdir(parents=True, exist_ok=True)
        init = dst_dir / "__init__.py"
        if not init.exists():
            init.write_text('"""Generated: compiled kernels."""\n')
        # Cython names the module after its source, so the source is copied under the
        # accel tree and compiled there; the copy is a build artifact, never edited.
        dst = dst_dir / f"{Path(rel).name}.py"
        shutil.copyfile(src, dst)
        if pxd.exists():
            shutil.copyfile(pxd, dst.with_suffix(".pxd"))
        exts.append(
            Extension(
                f"nefes._accel.{dotted}",
                [str(dst.relative_to(HERE))],
                extra_compile_args=COMPILE_ARGS,
            )
        )
    return exts


if os.environ.get("NEFES_BUILD_ACCEL", "").strip() not in ("", "0", "false", "no"):
    from Cython.Build import cythonize

    # A build asked to compile and finding nothing to compile has to say so.  The list above
    # is empty when no declaration file is beside any kernel, which is what a source tree
    # missing its .pxd files looks like; the kernels would still run under numba, so an
    # install that quietly ignored the request would look like it had honoured it.
    if not ACCEL_MODULES:
        raise SystemExit(
            "NEFES_BUILD_ACCEL is set, but no kernel has a .pxd declaration file beside it, "
            "so there is nothing to compile.  A source distribution that dropped them will "
            "do this; install from a checkout, or unset NEFES_BUILD_ACCEL to use numba."
        )

    setup(
        ext_modules=cythonize(
            _accel_extensions(),
            compiler_directives=DIRECTIVES,
            include_path=[str(HERE)],
        ),
    )
else:
    setup()
