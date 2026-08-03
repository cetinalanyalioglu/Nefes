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


@pytest.mark.slow
def test_a_source_distribution_carries_the_declarations_the_build_reads(tmp_path):
    """What decides whether a kernel compiles has to be in what a user installs from.

    ``NEFES_BUILD_ACCEL=1`` builds exactly those kernels with a ``.pxd`` beside them, so a
    distribution that dropped the declarations would compile nothing -- and the kernels
    still run under numba, so the install would look like it had done as it was asked.
    """
    import tarfile

    build_meta = pytest.importorskip("setuptools.build_meta")

    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        name = build_meta.build_sdist(str(tmp_path))
    finally:
        os.chdir(cwd)

    with tarfile.open(tmp_path / name) as tar:
        shipped = {n.split("/", 1)[1] for n in tar.getnames() if "/" in n}

    for pxd in sorted((ROOT / "nefes").rglob("*.pxd")):
        if "_accel" in pxd.parts:
            continue
        assert str(pxd.relative_to(ROOT)) in shipped, f"{pxd.name} is missing from the source distribution"

    # And nothing of a previous ahead-of-time build travels with it: that tree is written by
    # whichever machine last compiled, so what it holds is not a property of the release.
    assert not [n for n in shipped if n.startswith("nefes/_accel")]


@pytest.mark.slow
def test_a_wheel_built_from_what_is_tracked_carries_nothing_else(tmp_path):
    """A release is cut from a checkout, so a checkout is what the wheel must be built from here.

    Building in a working tree instead sweeps up whatever earlier builds left inside the package
    -- ``nefes/_accel`` above all, which every ahead-of-time build writes and git ignores.  A
    wheel that picked those up would differ between a machine that had compiled once and one
    that never had, with nothing in the sources to show why.  So this exports the tracked files,
    builds there, and holds that what comes out is the package and its declared data alone.
    """
    import zipfile

    # The build runs in this interpreter, so the backend has to be importable from it.
    pytest.importorskip("setuptools")

    export = tmp_path / "checkout"
    export.mkdir()
    tracked = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z"], capture_output=True, check=True).stdout.split(
        b"\0"
    )
    for raw in tracked:
        if not raw:
            continue
        rel = raw.decode()
        dst = export / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((ROOT / rel).read_bytes())

    proc = subprocess.run(
        [sys.executable, "-m", "pip", "wheel", ".", "--no-deps", "--no-build-isolation", "-w", "dist"],
        cwd=export,
        env={k: v for k, v in os.environ.items() if k != "NEFES_BUILD_ACCEL"},
        capture_output=True,
        text=True,
        timeout=1800,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]

    built = list((export / "dist").glob("nefes-*.whl"))
    assert len(built) == 1, built
    with zipfile.ZipFile(built[0]) as whl:
        names = whl.namelist()

    assert not [n for n in names if n.startswith("nefes/_accel")]
    assert not [n for n in names if n.endswith(".c")]
    # The species data is declared rather than swept in, so its absence would be just as quiet.
    assert "nefes/thermo/data/thermo.inp" in names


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


# --------------------------------------------------------------------------- #
# What the compiled kernels do besides arithmetic
# --------------------------------------------------------------------------- #
# A declared function still crosses into Python whenever it reaches a name the
# declarations do not cover, fetches a module attribute, or hands a value back as an
# object.  None of that is reported anywhere: the module compiled, the coverage report
# says so, and the call costs a few hundred nanoseconds instead of a few.
#
# So the routines a reacting assembly runs per edge or per iteration are held to doing
# none of it.  The check reads the generated C, which is the only place that says what
# was emitted; where there is no build tree it skips rather than passing vacuously.

ACCEL_C = ROOT / "nefes" / "_accel"

# Per module, the routines a solve runs per edge or oftener.
HOT_CHAIN = {
    "thermo/kernel.c": (
        "species_thermo9",
        "_cea_lambda",
        "_mix_cp_h",
        "equilibrate_hp",
        "_attach_equil_imag",
        "equil_state_cs",
    ),
    "thermo/edge_state.c": (
        "eq_kernel_state_from_Z_warm",
        "_ke_root_real",
        "_ke_inner_state",
        "_ke_secant",
        "eq_kernel_state_ke_warm",
        "eq_frozen_state_ke",
        "eq_marker_state_ke_warm",
        "_attach_ke_state",
        "_ke_solve",
        "_xi_to_Z",
        # The offsets the closures build their bundle views from.  Reading the views
        # whole, which makes an object of each, is done in `nefes.chem.chemistry` --
        # ordinary Python, where reshaping an array is free.
        "_product_base",
        "_feed_base",
        "_weights_at",
    ),
    "thermo/api.c": ("thermo_state", "thermo_state_warm", "thermo_total_pressure"),
    "assembly/recover.c": ("recover_edge", "recover_all"),
    "assembly/closure.c": ("closure_solve",),
    # The sweeps these sit in run per edge and per unknown, so a lookup inside one is
    # paid a great many times over.
    "assembly/assemble.c": ("assemble_residual", "jacobian_fill"),
    "elements/kernels.c": ("node_residual", "node_donor"),
    "assembly/smooth.c": ("smooth_step", "smooth_min", "smooth_abs", "marker_gate"),
}

# What none of them may do.  Each is a crossing into Python: a name resolved through the
# module dictionary, a call to something the declarations do not cover, or a typed buffer
# turned into an object to be passed as one.
FORBIDDEN = {
    "reads a name through the module dictionary": "GetModuleGlobalName",
    "calls out into Python": "__Pyx_PyObject_Call",
    "builds a memoryview object": "memoryview_fromslice",
    "builds a tuple": "PyTuple_New",
    "boxes a float": "PyFloat_FromDouble",
    "boxes an integer": "PyLong_From",
}


def _c_body(source: str, brace: int) -> str:
    """The function body starting at ``brace``, by matching braces."""
    depth = 0
    for i in range(brace, len(source)):
        if source[i] == "{":
            depth += 1
        elif source[i] == "}":
            depth -= 1
            if depth == 0:
                return source[brace : i + 1]
    return source[brace:]


def _compiled_bodies(rel: str, wanted):
    """Each named function's generated C, however many specializations it has."""
    import re

    source = (ACCEL_C / rel).read_text()
    for match in re.finditer(r"\nstatic [^\n;]*?(__pyx_(?:fuse_\d+__pyx_)?f_\w+)\([^;{]*?\)\s*\{", source, re.S):
        name = next((w for w in wanted if match.group(1).endswith("_" + w)), None)
        if name is not None:
            yield name, _c_body(source, source.index("{", match.start()))


@pytest.mark.skipif(not ACCEL_C.exists(), reason="no ahead-of-time build to read")
def test_no_compiled_kernel_builds_a_python_object():
    """Not a list of routines that must stay in C, but all of them.

    The curated set below says which ones are checked by name; this says the count is
    zero, so a routine added later is covered without anyone remembering to list it.
    Nothing in a kernel needs an object: the values that go to Python are written into
    space the caller owns, and the caller -- which is Python -- makes whatever it wants
    of them there.
    """
    import ast
    import re

    crossings = []
    for py in sorted((ROOT / "nefes").rglob("*.py")):
        if "_accel" in py.parts or not py.with_suffix(".pxd").exists():
            continue
        ours = {n.name for n in ast.parse(py.read_text()).body if isinstance(n, ast.FunctionDef)}
        c = ACCEL_C / py.relative_to(ROOT / "nefes").with_suffix(".c")
        if not c.is_file():
            continue
        source = c.read_text()
        for match in re.finditer(r"\nstatic [^\n;]*?(__pyx_(?:fuse_\d+__pyx_)?f_\w+)\([^;{]*?\)\s*\{", source, re.S):
            name = next((o for o in ours if match.group(1).endswith("_" + o)), None)
            if name is None:
                continue
            body = _c_body(source, source.index("{", match.start()))
            for description, marker in FORBIDDEN.items():
                if marker in body:
                    crossings.append(f"{py.stem}::{name} {description} ({body.count(marker)}x)")

    assert not crossings, (
        "a compiled kernel builds a Python object. Write the values into space the "
        "caller owns instead, and let the caller -- which is Python -- make what it "
        "wants of them:\n  " + "\n  ".join(sorted(set(crossings)))
    )


@pytest.mark.skipif(not ACCEL_C.exists(), reason="no ahead-of-time build to read")
@pytest.mark.parametrize("rel", sorted(HOT_CHAIN))
def test_the_hot_chain_stays_in_c(rel):
    if not (ACCEL_C / rel).is_file():
        pytest.skip(f"{rel} not built")

    crossings = []
    seen = set()
    for name, body in _compiled_bodies(rel, HOT_CHAIN[rel]):
        seen.add(name)
        for description, marker in FORBIDDEN.items():
            if marker in body:
                crossings.append(f"{rel}::{name} {description} ({body.count(marker)}x)")

    missing = set(HOT_CHAIN[rel]) - seen
    assert not missing, f"not found in the generated C, so nothing was checked: {sorted(missing)}"
    assert not crossings, (
        "these run per edge or oftener and must stay in C; each crossing below costs "
        "hundreds of nanoseconds where a C call costs two:\n  " + "\n  ".join(crossings)
    )


# The strongest form of the same rule: a routine declared `nogil` cannot contain a Python
# operation, because the compiler refuses to build one that does.  Where it can be had it
# is worth more than any check here -- it fails at the build rather than in a test, and it
# holds for code nobody thought to list.  These are the per-node kernels of the residual
# sweep, and declaring them so is what found `est[ES_AREA, e].real`: an attribute access
# on a value whose type is generic, which `kreal` exists to spell.
NOGIL_KERNELS = {
    "nefes/elements/kernels.pxd": ("node_donor", "node_residual"),
    "nefes/assembly/smooth.pxd": ("smooth_step", "smooth_min", "smooth_abs", "marker_gate"),
    "nefes/assembly/dense.pxd": ("lu_solve_copy", "lu_factor"),
    "nefes/thermo/kernel.pxd": ("species_thermo9", "_cea_lambda"),
}


@pytest.mark.parametrize("rel", sorted(NOGIL_KERNELS))
def test_the_innermost_kernels_are_declared_nogil(rel):
    import re

    text = (ROOT / rel).read_text()
    for name in NOGIL_KERNELS[rel]:
        match = re.search(rf"cpdef[^\n]*\b{re.escape(name)}\(", text)
        assert match, f"{name} is not declared in {rel}"
        # The declaration runs to its closing parenthesis and whatever follows on that line.
        tail = text[match.start() : text.find("\n", text.index(")", match.start()))]
        assert "nogil" in tail, (
            f"{rel}::{name} should be `noexcept nogil`. Without it the compiler emits an "
            "error check after every call, and permits Python operations inside a routine "
            "the residual sweep runs per node."
        )
