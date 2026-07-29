"""The annotated modules are checked, and the list of them only grows.

Annotations nothing reads are prose that happens to sit in a signature: they drift from the
code, and a reader trusts them anyway.  So the modules that claim to be typed are checked
here, in the suite, which is the thing that actually gets run.

``pyproject.toml`` holds the list.  Typing a module means annotating it and adding it there;
until then it is ignored, so the checker's silence never means nobody looked.
"""

import pathlib
import shutil
import subprocess
import sys
import tomllib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def typed_modules():
    """The modules `pyproject.toml` opts in to checking."""
    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text())
    for override in cfg["tool"]["mypy"]["overrides"]:
        if override.get("ignore_errors") is False:
            return list(override["module"])
    return []


def test_the_opted_in_modules_exist():
    """A module named in the list but not on disk would be checked silently and vacuously."""
    for name in typed_modules():
        assert name.startswith("nefes"), name
        path = ROOT / (name.replace(".", "/") + ".py")
        assert path.is_file(), f"{name} is opted into type checking but there is no {path}"


def test_the_public_element_catalog_is_typed():
    """The factories are the surface a user touches first, so they are the first typed.

    Named rather than left to the list above: this is the module whose annotations are worth
    the most, and a later edit that dropped it from the list should fail here.
    """
    assert "nefes.elements.catalog" in typed_modules()


@pytest.mark.slow
def test_mypy_is_clean_on_the_typed_modules():
    if shutil.which("mypy") is None:
        pytest.skip("mypy is not installed (it ships in the dev extra)")
    proc = subprocess.run(
        [sys.executable, "-m", "mypy"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert proc.returncode == 0, proc.stdout[-4000:] or proc.stderr[-4000:]
