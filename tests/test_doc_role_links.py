"""Check the pass that turns the docstrings' cross-reference markers into doc links.

The pass under test is ``docs/_scripts/resolve_roles.py``, a Quarto pre-render step that
rewrites the generated API pages.  The rules it has to keep are: link only when exactly one
documented object matches, break a tie by the class the page documents, leave anything else
as plain code, and change nothing on a second run.
"""

import importlib.util
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "docs" / "_scripts" / "resolve_roles.py"


def _load():
    """Import the script by path, since ``docs/_scripts`` is not an importable package."""
    spec = importlib.util.spec_from_file_location("resolve_roles", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    #  Registered before execution because the module builds a dataclass, which looks
    #  itself up in sys.modules while it resolves the annotations.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


rr = _load()


@pytest.fixture
def inv():
    """A stand-in inventory covering the cases the resolver has to separate.

    It holds two classes that share a method name, a class reachable under two names, and a
    module-level function whose name repeats as a method elsewhere.
    """
    inventory = rr.Inventory()
    pairs = {
        "nefes.shell.Network": "reference/api/shell.Network.html#nefes.shell.Network",
        "nefes.shell.network.Network": "reference/api/shell.Network.html#nefes.shell.Network",
        "nefes.shell.Solution": "reference/api/shell.Solution.html#nefes.shell.Solution",
        "nefes.shell.network.Solution": "reference/api/shell.Solution.html#nefes.shell.Solution",
        "nefes.shell.Network.solve": "reference/api/shell.Network.html#nefes.shell.Network.solve",
        "nefes.shell.Network.problem": "reference/api/shell.Network.html#nefes.shell.Network.problem",
        "nefes.shell.network.Network.to_yaml": "reference/api/shell.Network.html#nefes.shell.Network.to_yaml",
        "nefes.shell.network.Solution.to_yaml": "reference/api/shell.Solution.html#nefes.shell.Solution.to_yaml",
        "nefes.shell.network.Network.trajectory": "reference/api/shell.Network.html#nefes.shell.Network.trajectory",
        "nefes.elements.catalog.duct": "reference/api/elements.catalog.duct.html#nefes.elements.catalog.duct",
    }
    inventory.uri_of.update(pairs)
    inventory.classes.update(
        {
            "nefes.shell.Network",
            "nefes.shell.network.Network",
            "nefes.shell.Solution",
            "nefes.shell.network.Solution",
        }
    )
    return inventory


def test_exact_name_resolves(inv) -> None:
    assert rr.resolve("func", "nefes.elements.catalog.duct", "", inv).endswith("#nefes.elements.catalog.duct")


def test_bare_name_resolves_by_its_ending(inv) -> None:
    """A docstring writing the bare ``solve`` finds the one documented object called that."""
    assert rr.resolve("meth", "solve", "", inv).endswith("#nefes.shell.Network.solve")


def test_names_sharing_one_page_are_not_a_tie(inv) -> None:
    """Two names for the same object are one match, because they share a page."""
    assert rr.resolve("class", "Solution", "", inv).endswith("#nefes.shell.Solution")


def test_tie_is_broken_by_the_documented_class(inv) -> None:
    """``to_yaml`` belongs to whichever class the page in hand documents."""
    assert rr.resolve("meth", "to_yaml", "Network", inv).endswith("#nefes.shell.Network.to_yaml")
    assert rr.resolve("meth", "to_yaml", "Solution", inv).endswith("#nefes.shell.Solution.to_yaml")


def test_unbroken_tie_gives_no_link(inv) -> None:
    """With no owning class to choose by, an ambiguous target stays plain."""
    assert rr.resolve("meth", "to_yaml", "", inv) == ""
    assert rr.resolve("meth", "to_yaml", "ForcedResponse", inv) == ""


def test_final_component_resolves_a_shorter_public_path(inv) -> None:
    """``nefes.Solution`` is the public spelling of ``nefes.shell.Solution``."""
    assert rr.resolve("class", "nefes.Solution", "", inv).endswith("#nefes.shell.Solution")


def test_module_level_name_never_links_to_a_method(inv) -> None:
    """The free ``trajectory`` and ``Network.trajectory`` are different objects."""
    assert rr.resolve("func", "nefes.perturbation.trajectory", "", inv) == ""


def test_module_target_is_never_matched_on_its_final_part(inv) -> None:
    assert rr.resolve("mod", "nefes.shell.network", "", inv) == ""


def test_undocumented_target_gives_no_link(inv) -> None:
    assert rr.resolve("func", "_gamma_minus_one", "", inv) == ""
    assert rr.resolve("attr", "ports", "", inv) == ""


def test_page_class_reads_the_documented_object(inv) -> None:
    assert rr.page_class("shell.Network") == "Network"
    assert rr.page_class("perturbation.EigenmodeResult") == "EigenmodeResult"
    assert rr.page_class("elements.catalog.duct") == ""


def test_marker_becomes_a_link_and_a_bare_code_span(inv) -> None:
    text = "Call :meth:`solve` and then :func:`_private`.\n"
    out = rr.rewrite_text(text, "shell.Network", inv)
    assert out == "Call [`solve`](#nefes.shell.Network.solve) and then `_private`.\n"


def test_same_page_target_links_by_heading_only(inv) -> None:
    """A link within one page carries no file name, so it jumps instead of reloading."""
    out = rr.rewrite_text("See :meth:`solve`.", "shell.Network", inv)
    assert "(#nefes.shell.Network.solve)" in out


def test_other_page_target_links_by_file_name(inv) -> None:
    out = rr.rewrite_text("Returns a :class:`Solution`.", "shell.Network", inv)
    assert out == "Returns a [`Solution`](shell.Solution.html#nefes.shell.Solution)."


def test_tilde_shows_only_the_final_component(inv) -> None:
    out = rr.rewrite_text("See :class:`~nefes.shell.Solution`.", "shell.Network", inv)
    assert out == "See [`Solution`](shell.Solution.html#nefes.shell.Solution)."


def test_marker_in_a_table_cell_is_rewritten(inv) -> None:
    out = rr.rewrite_text("| solve | Runs :meth:`solve`. |\n", "shell.Network", inv)
    assert out == "| solve | Runs [`solve`](#nefes.shell.Network.solve). |\n"


def test_fenced_code_is_left_alone(inv) -> None:
    text = "Prose :meth:`solve`.\n\n```python\n#  :meth:`solve`\n```\n\nMore :meth:`solve`.\n"
    out = rr.rewrite_text(text, "shell.Network", inv)
    assert out.count("[`solve`]") == 2
    assert "#  :meth:`solve`" in out


def test_target_without_a_heading_stays_plain(inv) -> None:
    """A documented attribute has no heading of its own, so a link to it would land nowhere."""
    anchors = {"shell.Network": {"nefes.shell.Network.solve"}}
    out = rr.rewrite_text("Read :attr:`problem` and call :meth:`solve`.", "shell.Network", inv, None, anchors)
    assert out == "Read `problem` and call [`solve`](#nefes.shell.Network.solve)."


def test_dead_summary_link_is_reduced_to_its_name(inv) -> None:
    """The generated summary tables link attributes that have no heading; those links go."""
    anchors = {"shell.Network": {"nefes.shell.Network.solve"}}
    text = "| [problem](#nefes.shell.Network.problem) | The compiled problem. |\n"
    text += "| [solve](#nefes.shell.Network.solve) | Solve the mean flow. |\n"
    out = rr.rewrite_text(text, "shell.Network", inv, None, anchors)
    assert out.startswith("| problem | The compiled problem. |\n")
    assert "[solve](#nefes.shell.Network.solve)" in out


def test_summary_links_are_untouched_without_the_heading_list(inv) -> None:
    text = "| [problem](#nefes.shell.Network.problem) | The compiled problem. |\n"
    assert rr.rewrite_text(text, "shell.Network", inv) == text


def test_collect_anchors_reads_the_heading_markers(tmp_path: Path) -> None:
    page = tmp_path / "shell.Network.qmd"
    page.write_text(
        "# shell.Network { #nefes.shell.Network }\n\n" "## Attributes\n\n" "### solve { #nefes.shell.Network.solve }\n",
        encoding="utf-8",
    )
    assert rr.collect_anchors(tmp_path) == {"shell.Network": {"nefes.shell.Network", "nefes.shell.Network.solve"}}


def test_second_run_changes_nothing(inv) -> None:
    """The output holds no markers, so the pass is safe to run over its own result."""
    text = "Call :meth:`solve`, see :class:`Solution`, and :func:`nothing_here`.\n"
    once = rr.rewrite_text(text, "shell.Network", inv)
    assert rr.rewrite_text(once, "shell.Network", inv) == once


def test_tally_counts_what_was_linked_and_what_was_not(inv) -> None:
    tally: Counter = Counter()
    rr.rewrite_text("Call :meth:`solve` then :func:`missing`.", "shell.Network", inv, tally)
    assert tally["linked"] == 1
    assert tally["plain"] == 1
    assert tally["unresolved:missing"] == 1


def test_missing_inventory_reads_as_empty(tmp_path: Path) -> None:
    """Before the first API build there is no inventory, and the pass must still run."""
    empty = rr.load_inventory(tmp_path / "absent.json")
    assert empty.uri_of == {}
    assert rr.rewrite_text("See :meth:`solve`.", "shell.Network", empty) == "See `solve`."


def test_heading_link_written_by_hand_survives(inv) -> None:
    """Only a link naming a documented object is judged; a section link is left alone."""
    anchors = {"shell.Network": {"nefes.shell.Network.solve"}}
    text = "Read [the parameters](#parameters) below.\n"
    assert rr.rewrite_text(text, "shell.Network", inv, None, anchors) == text


def test_empty_inventory_leaves_the_summary_links_alone(inv) -> None:
    """With nothing to match against, the pass must not strip the links already there."""
    text = "| [solve](#nefes.shell.Network.solve) | Solve the mean flow. |\n"
    anchors = {"shell.Network": set()}
    assert rr.rewrite_text(text, "shell.Network", rr.Inventory(), None, anchors) == text


def test_the_whole_generated_reference_comes_out_clean(tmp_path: Path) -> None:
    """Run the pass over a copy of the real pages: no marker left, and no link left dead.

    This is the end-to-end claim, on the real corpus rather than a stand-in.  A copy is used
    so the result does not depend on whether the pages on disk have been through the pass.
    """
    source = REPO_ROOT / "docs" / "reference" / "api"
    pages = sorted(source.glob("*.qmd"))
    if not pages or not (REPO_ROOT / "docs" / "objects.json").exists():
        pytest.skip("the API pages and their inventory are generated at doc build time")
    for page in pages:
        shutil.copy(page, tmp_path / page.name)

    inv = rr.load_inventory(REPO_ROOT / "docs" / "objects.json")
    anchors = rr.collect_anchors(tmp_path)
    tally: Counter = Counter()
    for page in sorted(tmp_path.glob("*.qmd")):
        rr.rewrite_page(page, inv, tally, anchors)

    dead, markers, links = [], [], 0
    for page in sorted(tmp_path.glob("*.qmd")):
        text = page.read_text(encoding="utf-8")
        if rr.ROLE_PATTERN.search(text):
            markers.append(page.name)
        for tick, _name, fragment in re.findall(r"\[(`?)([^\]]+)\1\]\(#([^)\s]+)\)", text):
            links += bool(tick)
            if fragment in inv.uri_of and fragment not in anchors[page.stem]:
                dead.append((page.name, fragment))
    assert markers == []
    assert dead == []
    assert links > 0, "the reference should carry cross-reference links"
    assert tally["plain"] == 0 or tally["linked"] > 0
