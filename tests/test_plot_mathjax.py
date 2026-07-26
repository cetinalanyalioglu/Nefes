"""The MathJax loader that makes ``$...$`` figure labels typeset (`use_mathjax`)."""

import json
from pathlib import Path

import IPython.display
import pytest

from nefes.plotting import MATHJAX_URL, use_mathjax

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


@pytest.fixture
def shown(monkeypatch):
    """Collect what :func:`use_mathjax` hands to the notebook instead of displaying it."""
    seen: list[str] = []
    monkeypatch.setattr(IPython.display, "display", lambda obj: seen.append(obj.data))
    return seen


def test_loader_pulls_in_mathjax(shown):
    use_mathjax()
    assert len(shown) == 1
    assert MATHJAX_URL in shown[0]
    assert "<script>" in shown[0]


def test_loader_leaves_an_existing_mathjax_alone(shown):
    """A front end that already exposes MathJax keeps it: one page, one library."""
    use_mathjax()
    assert "if (window.MathJax) { return; }" in shown[0]


def test_loader_does_not_typeset_the_page_itself(shown):
    """Only Plotly's labels go through this copy; the front end keeps its Markdown."""
    use_mathjax()
    assert "skipStartupTypeset: true" in shown[0]


def test_loader_takes_a_local_copy(shown):
    use_mathjax(url="/files/mathjax/MathJax.js?config=TeX-AMS-MML_SVG")
    assert 'src = "/files/mathjax/MathJax.js?config=TeX-AMS-MML_SVG"' in shown[0]
    assert MATHJAX_URL not in shown[0]


def test_url_is_quoted_into_the_script(shown):
    """Whatever the address, it reaches the page as one JavaScript string."""
    use_mathjax(url='a"b')
    assert 'src = "a\\"b"' in shown[0]


@pytest.mark.parametrize("path", sorted(EXAMPLES.glob("**/*.ipynb")), ids=lambda p: str(p.relative_to(EXAMPLES)))
def test_notebooks_load_mathjax(path: Path) -> None:
    """A notebook that themes its figures also brings in what typesets their labels."""
    src = "\n".join(
        "".join(cell["source"]) for cell in json.loads(path.read_text())["cells"] if cell["cell_type"] == "code"
    )
    if "use_nefes_theme()" not in src:
        pytest.skip("notebook builds no figures")
    assert "use_mathjax(" in src, "themed notebook does not load MathJax"
