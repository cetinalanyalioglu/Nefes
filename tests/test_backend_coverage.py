"""Kernel coverage: what is compiled, and that a shortfall is never silent.

Under the ahead-of-time backend there is no run-time compiler to fall back on, so a
kernel module that was not built runs as plain Python -- orders of magnitude slower than
either compiler, and slow in a way that looks like working.  These tests hold the
machinery that makes such a shortfall visible: an inventory that the build and the
runtime both read, a report that names what is interpreted, and a warning that fires
before anyone reaches a profiler.
"""

import os
import pathlib
import subprocess
import sys

import pytest

from nefes import backend, backend_report
from nefes._backend import coverage
from nefes._backend._kernel_modules import KERNEL_MODULES

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_the_inventory_names_modules_that_exist():
    for name in KERNEL_MODULES:
        assert (ROOT / "nefes" / f"{name.replace('.', '/')}.py").is_file(), name


def test_the_inventory_has_no_duplicates():
    assert len(set(KERNEL_MODULES)) == len(KERNEL_MODULES)


def test_every_kernel_module_is_in_the_inventory():
    """A module that applies the backend's decoration is a kernel module by definition.

    Ported modules call ``jit_kernels``; this keeps the inventory from falling behind them,
    since a kernel module missing from it would never be counted as uncovered.
    """
    declared = set(KERNEL_MODULES)
    for path in (ROOT / "nefes").rglob("*.py"):
        # _backend defines the decoration rather than applying it, and _accel is built
        if {"_accel", "_backend"} & set(path.parts):
            continue
        if "jit_kernels(__name__" not in path.read_text():
            continue
        name = ".".join(path.relative_to(ROOT / "nefes").with_suffix("").parts)
        if name == "assembly._prim":
            continue  # a header when compiled, so there is no module to build or count
        assert name in declared, f"{name} applies jit_kernels but is not in KERNEL_MODULES"


def test_coverage_partitions_the_inventory():
    compiled, interpreted = coverage()
    assert set(compiled) | set(interpreted) == set(KERNEL_MODULES)
    assert not set(compiled) & set(interpreted)


def test_numba_covers_everything():
    """numba compiles each kernel on first call, so nothing is left interpreted."""
    if backend() != "numba":
        pytest.skip("not on the numba backend")
    _compiled, interpreted = coverage()
    assert interpreted == ()


def test_the_report_names_what_is_interpreted():
    _compiled, interpreted = coverage()
    text = backend_report()
    assert backend() in text
    for name in interpreted:
        assert name in text


def _run(backend_name, code):
    env = dict(os.environ, NEFES_BACKEND=backend_name, PYTHONWARNINGS="always")
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=600)


def test_a_partial_compiled_build_warns_on_import():
    """The shortfall has to announce itself; discovering it by profiling is too late.

    What the build covers is a property of the session that selects it, so the count comes
    from the subprocess rather than from this one -- a session on another backend reports no
    compiled modules whatever is built.
    """
    from nefes._backend import available

    if "accel" not in available():
        pytest.skip("no compiled build in this install")
    proc = _run("accel", "from nefes._backend import coverage; print(len(coverage()[1]))")
    assert proc.returncode == 0, proc.stderr
    if int(proc.stdout.strip()) == 0:
        assert "RuntimeWarning" not in proc.stderr  # a complete build has nothing to warn about
        return
    assert "plain Python" in proc.stderr
    assert "kernel modules" in proc.stderr


def test_a_source_only_accel_tree_is_not_a_backend(tmp_path):
    """The build mirrors each kernel source into ``_accel`` before compiling it.

    So the tree exists well before anything in it can run, and an install that carried
    those copies without a compiler would otherwise announce a backend whose modules all
    fall back to plain Python -- the shortfall this file exists to make loud, arrived at
    by claiming a build that never happened.
    """
    from nefes._backend import _accel_available

    accel = tmp_path / "_accel"
    (accel / "assembly").mkdir(parents=True)
    (accel / "__init__.py").write_text("MODULES = ['assembly.smooth']\n")
    (accel / "assembly" / "smooth.py").write_text("")
    assert not _accel_available(str(accel))

    (accel / "assembly" / "smooth.cpython-312-x86_64-linux-gnu.so").write_bytes(b"")
    assert _accel_available(str(accel))


def test_the_compiled_import_hook_answers_without_importing():
    """The redirect sits ahead of the import machinery, so it must import nothing itself.

    An import taken inside it is handed back to it, and the session ends in unbounded
    recursion rather than in an error that names the cause.  Nothing pulls in
    ``importlib.util`` on a bare install, which is the ordinary case where no run-time
    compiler exists; a desktop session hides it behind whatever imported it first.
    """
    from nefes._backend import available

    if "accel" not in available():
        pytest.skip("no compiled build in this install")
    code = "import sys; sys.modules.pop('importlib.util', None)\nimport nefes; print(nefes.backend())"
    proc = _run("accel", code)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "accel"


def test_the_build_list_is_derived_from_the_inventory():
    """setup.py must take the same list, or coverage would report on the wrong set."""
    text = (ROOT / "setup.py").read_text()
    assert "_kernel_modules.py" in text
    assert "KERNEL_MODULES" in text


# --------------------------------------------------------------------------- #
# Coverage within a module, not merely of it
# --------------------------------------------------------------------------- #
# A module reported as compiled can still hold a function the declarations do not cover.
# Cython gives that one a Python signature -- every argument boxed on the way in, an array
# argument the expensive kind -- and nothing says so: the module compiled, the report says
# so, and the call costs a few hundred nanoseconds instead of a few.  Measured on this
# package, a declared call is 2.3 ns and an undeclared one at the equilibrium splice's
# argument shape is 583 ns.
#
# So a function must be either declared or explained.  Naming it in a comment in the same
# `.pxd` counts as explaining it, which keeps the reason where the declarations are rather
# than in a list here that would drift from them.

# `_prim.pxd` is a full rewrite rather than an augmenting header: its bodies are written
# twice on purpose, so its names deliberately do not correspond.
_FULL_REWRITES = {"_prim.pxd"}


def _kernel_sources():
    """Each kernel body paired with the declarations that augment it."""
    for pxd in sorted((ROOT / "nefes").rglob("*.pxd")):
        if pxd.name in _FULL_REWRITES or "_accel" in pxd.parts:
            continue
        py = pxd.with_suffix(".py")
        if py.is_file():
            yield py, pxd


def test_every_kernel_function_is_declared_or_says_why():
    import ast

    unexplained = []
    for py, pxd in _kernel_sources():
        text = pxd.read_text()
        for node in ast.parse(py.read_text()).body:
            if isinstance(node, ast.FunctionDef) and node.name not in text:
                unexplained.append(f"{py.relative_to(ROOT)}:{node.lineno} {node.name}")

    assert not unexplained, (
        "these functions are neither declared in their sibling .pxd nor named in a "
        "comment there saying why not, so they compile to Python-level calls without "
        "anything reporting it:\n  " + "\n  ".join(unexplained)
    )


def test_the_declarations_cover_the_hot_equilibrium_chain():
    """The routines a reacting assembly runs tens of thousands of times, named.

    The roll-call above catches a function nobody thought about.  This catches one
    somebody thought about and got wrong: these are on the per-edge path, so an
    undeclared one is not a judgement call about a cold routine but a mistake.
    """
    declared = (ROOT / "nefes" / "thermo" / "kernel.pxd").read_text()
    for name in (
        "species_thermo9",
        "_cea_lambda",
        "_equil_sens",
        "_attach_equil_imag",
        "equilibrate_hp",
        "equilibrate_hp_cs",
        "equil_state_cs",
        "equilibrium_sound_speed",
    ):
        assert f"{name}(" in declared, f"{name} is on the hot path and must be declared"


def test_the_engines_constants_are_c_globals():
    """Left Python, each use of one is a lookup in the module dictionary.

    ``RU`` sits in the hottest expression the package has and the rest are the Newton
    loop's own control, so all of them are read once per iteration or oftener.
    """
    declared = (ROOT / "nefes" / "thermo" / "kernel.pxd").read_text()
    for name in ("RU", "TOL", "MAX_ITER", "TRACE", "LN_TRACE_CAP", "MOLE_FRAC_FLOOR"):
        assert f" {name}\n" in declared, f"{name} should be a C global, not a module attribute"
