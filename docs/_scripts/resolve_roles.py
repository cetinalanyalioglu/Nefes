#!/usr/bin/env python3
"""Turn the cross-reference markers in the generated API pages into links.

The docstrings write cross-references in the Sphinx form ``:func:`duct``` or
``:meth:`Network.solve```.  Quarto does not understand that form, so it reaches the
rendered page verbatim, marker and all.  This script rewrites each marker in the pages
that ``quartodoc build`` generates under ``docs/reference/api``:

* a marker whose target names a documented object becomes a link to that object,
  displayed as plain code;
* a marker whose target names anything else (a private helper, an undocumented module)
  becomes plain code with no link.

The target is matched against ``docs/objects.json``, the inventory ``quartodoc build``
writes alongside the pages.  Three matches are tried in turn, and the first that lands on
exactly one page wins:

1. the target as written;
2. the target as a trailing part of a documented name, so the bare ``solve`` in a
   docstring finds ``nefes.shell.Network.solve``;
3. the final component alone, so ``nefes.Solution`` finds ``nefes.shell.Solution``.

Ties are broken by the class the page documents, which is what a bare ``to_yaml`` means
on the page for ``Network``.  A target that stays ambiguous, or that agrees with no
documented name, is left as plain code: a link to the wrong object would be worse than no
link at all.  The third match additionally requires that both names are the same kind of
thing, either both members of a class or both not, so a module-level function never
links to a same-named method.

A page offers a destination only for the objects it gives a heading to, and a class
attribute reaches the summary table without one.  The pass therefore reads the headings it
finds and keeps only the links that land somewhere, which also drops the dead links
quartodoc writes into those summary tables; the attribute name stays, as text.

Only generated pages are rewritten, and the docstrings themselves are never touched.
Running the script twice changes nothing the second time, because the output holds no
markers.  This runs as a Quarto ``pre-render`` step configured in
``docs/_quarto-full.yml``, after ``quartodoc build``.

The routines this module exports are ``main``, ``rewrite_page``, ``rewrite_text``,
``resolve``, and the ``Inventory`` that holds the documented objects.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

DOCS_DIR = Path(__file__).resolve().parent.parent
API_DIR = DOCS_DIR / "reference" / "api"
INVENTORY = DOCS_DIR / "objects.json"

#  The Sphinx cross-reference markers that appear in the docstrings, with the optional
#  ``py:`` domain prefix. The target is everything between the backticks.
ROLE_PATTERN = re.compile(r":(?:py:)?(func|meth|class|mod|attr|obj|data|exc):`([^`\n]+)`")

#  Fenced code blocks are copied through untouched: a marker inside one is being shown,
#  not used.
FENCE_PATTERN = re.compile(r"^[ \t]*(```+|~~~+).*?^[ \t]*\1[ \t]*$", re.DOTALL | re.MULTILINE)

#  A module is never the final component of a documented function or class, so the
#  final-component match is skipped for module targets.
NO_FINAL_MATCH = frozenset({"mod"})

#  quartodoc marks the place a link can land by putting an identifier in braces after the
#  heading, as in ``### solve { #nefes.shell.Network.solve }``.
ANCHOR_PATTERN = re.compile(r"^#+[ \t]+.*\{[ \t]*#([^\s}]+)[ \t]*\}[ \t]*$", re.MULTILINE)

#  A link quartodoc writes in its own summary tables, as in
#  ``| [problem](#nefes.shell.Network.problem) | The compiled problem ... |``.  Only the
#  ones naming a documented object are considered; a link to a section heading such as
#  ``[the parameters](#parameters)`` is none of this pass's business.
SUMMARY_LINK_PATTERN = re.compile(r"\[([^\]`\n]+)\]\(#([^)\s]+)\)")

#  How many unresolved targets to name before summarizing the rest.
REPORT_LIMIT = 20


@dataclass
class Inventory:
    """The documented objects, indexed for the three matches this script tries.

    Parameters
    ----------
    uri_of : dict of {str : str}
        Page address of each documented name, relative to the docs directory.
    classes : set of str
        Every documented name that is a class, used to tell a member of a class from a
        module-level name.

    See also
    --------
    load_inventory : Read one from the file ``quartodoc build`` writes.
    """

    uri_of: dict[str, str] = field(default_factory=dict)
    classes: set[str] = field(default_factory=set)

    def pages_for(self, target: str) -> dict[str, str]:
        """Documented names ending in ``target``, keyed by the page each one is on.

        A documented object reachable under several names (``nefes.shell.Network`` and
        ``nefes.shell.network.Network``) is one entry, because those names share a page.
        """
        found: dict[str, str] = {}
        for name, uri in self.uri_of.items():
            if name == target or name.endswith("." + target):
                found.setdefault(uri, name)
        return found

    def is_member(self, name: str) -> bool:
        """Whether ``name`` is a member of a class rather than a module-level name."""
        parent = name.rpartition(".")[0]
        if not parent:
            return False
        if parent in self.classes:
            return True
        #  A name the inventory does not carry is judged by its parent's spelling: the
        #  package writes classes capitalized and modules in lower case.
        return parent.rpartition(".")[2][:1].isupper()


def load_inventory(path: Path = INVENTORY) -> Inventory:
    """Read the object inventory written by ``quartodoc build``.

    Parameters
    ----------
    path : Path, optional
        The inventory file, ``docs/objects.json`` by default.

    Returns
    -------
    Inventory
        Empty if the file is absent, which is the state before the first API build.
    """
    if not path.exists():
        return Inventory()
    data = json.loads(path.read_text(encoding="utf-8"))
    inv = Inventory()
    for item in data.get("items", []):
        if item.get("domain") != "py":
            continue
        inv.uri_of.setdefault(item["name"], item["uri"])
        if item.get("role") == "class":
            inv.classes.add(item["name"])
    return inv


def page_class(stem: str) -> str:
    """The class a generated page documents, or ``""`` if it documents a free function.

    The generated file name is the object path with the package name dropped, so
    ``shell.Network`` documents a class and ``elements.catalog.duct`` does not.

    Examples
    --------
    >>> page_class("perturbation.EigenmodeResult")
    'EigenmodeResult'
    >>> page_class("elements.catalog.duct")
    ''
    """
    for part in reversed(stem.split(".")):
        if part[:1].isupper():
            return part
    return ""


def _pick(pages: dict[str, str], owner: str) -> str:
    """The one page in ``pages``, or the one belonging to ``owner``, or ``""``."""
    if len(pages) == 1:
        return next(iter(pages))
    if owner:
        narrowed = [uri for uri, name in pages.items() if ("." + owner + ".") in name]
        if len(narrowed) == 1:
            return narrowed[0]
    return ""


def resolve(role: str, target: str, owner: str, inv: Inventory) -> str:
    """Page address for a cross-reference target, or ``""`` when it is not documented.

    Parameters
    ----------
    role : str
        The marker name, such as ``"func"`` or ``"class"``.
    target : str
        The target as the docstring writes it, without a leading ``~`` or ``.``.
    owner : str
        The class documented by the page holding the marker, used to break ties; pass
        ``""`` when the page documents a free function.
    inv : Inventory
        The documented objects.

    Returns
    -------
    str
        The address relative to the docs directory, fragment included, or ``""``.
    """
    if target in inv.uri_of:
        return inv.uri_of[target]
    uri = _pick(inv.pages_for(target), owner)
    if uri:
        return uri
    final = target.rpartition(".")[2]
    if role in NO_FINAL_MATCH or final == target:
        return ""
    uri = _pick(inv.pages_for(final), owner)
    if not uri:
        return ""
    #  Accept the shorter match only when the two names are the same kind of thing.
    name = inv.pages_for(final)[uri]
    return uri if inv.is_member(name) == inv.is_member(target) else ""


def _display(target: str) -> str:
    """The text a marker shows: its target, shortened to the final component after ``~``."""
    if target.startswith("~"):
        return target[1:].rpartition(".")[2]
    return target.lstrip(".")


def collect_anchors(directory: Path) -> dict[str, set[str]]:
    """The identifiers each generated page offers as a link destination, keyed by file name.

    The inventory names every documented object, but a page carries a destination only for
    the objects it gives a heading to.  Class attributes appear in a summary table without
    one, so a link to an attribute would land nowhere and is not worth making.
    """
    return {p.stem: set(ANCHOR_PATTERN.findall(p.read_text(encoding="utf-8"))) for p in directory.glob("*.qmd")}


def rewrite_text(
    text: str,
    stem: str,
    inv: Inventory,
    tally: Counter[str] | None = None,
    anchors: dict[str, set[str]] | None = None,
) -> str:
    """Replace every cross-reference marker in one page's text.

    Parameters
    ----------
    text : str
        The page source.
    stem : str
        The page's file name without its suffix, which names the object it documents.
    inv : Inventory
        The documented objects.
    tally : Counter, optional
        Collects ``"linked"``, ``"plain"``, ``"unlinked"``, and one entry per unresolved
        target.
    anchors : dict of {str : set of str}, optional
        Link destinations per page, from ``collect_anchors``.  When given, a target whose
        destination is absent is left as plain code, and a summary-table link naming a
        documented object with no destination is reduced to that name.

    Returns
    -------
    str
        The page source with each marker replaced by a link or by plain code.
    """
    counts = tally if tally is not None else Counter()
    owner = page_class(stem)
    here = (API_DIR / f"{stem}.qmd").parent

    def one(match: re.Match[str]) -> str:
        role, target = match.group(1), match.group(2)
        shown = _display(target)
        uri = resolve(role, target.lstrip("~."), owner, inv)
        page, _, fragment = uri.partition("#")
        if uri and anchors is not None and fragment not in anchors.get(Path(page).stem, set()):
            #  The object is documented, but not under a heading of its own.
            uri = ""
            counts["no-heading"] += 1
        if not uri:
            counts["plain"] += 1
            counts[f"unresolved:{target}"] += 1
            return f"`{shown}`"
        counts["linked"] += 1
        if Path(page).stem == stem:
            #  An object on this very page is reached by its heading alone, which jumps
            #  instead of reloading.
            return f"[`{shown}`](#{fragment})"
        relative = os.path.relpath(DOCS_DIR / page, here)
        return f"[`{shown}`]({relative}#{fragment})" if fragment else f"[`{shown}`]({relative})"

    def summary(match: re.Match[str]) -> str:
        name, fragment = match.group(1), match.group(2)
        if anchors is None or fragment not in inv.uri_of:
            return match.group(0)
        if fragment in anchors.get(stem, set()):
            return match.group(0)
        counts["unlinked"] += 1
        return name

    def both(chunk: str) -> str:
        return SUMMARY_LINK_PATTERN.sub(summary, ROLE_PATTERN.sub(one, chunk))

    parts: list[str] = []
    at = 0
    for fence in FENCE_PATTERN.finditer(text):
        parts.append(both(text[at : fence.start()]))
        parts.append(fence.group(0))
        at = fence.end()
    parts.append(both(text[at:]))
    return "".join(parts)


def rewrite_page(
    path: Path,
    inv: Inventory,
    tally: Counter[str] | None = None,
    anchors: dict[str, set[str]] | None = None,
) -> bool:
    """Rewrite one generated page in place, reporting whether anything changed."""
    text = path.read_text(encoding="utf-8")
    new = rewrite_text(text, path.stem, inv, tally, anchors)
    if new == text:
        return False
    path.write_text(new, encoding="utf-8")
    return True


def main(argv: list[str] | None = None) -> int:
    """Rewrite the markers in every generated API page and report what was found.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments; ``sys.argv[1:]`` by default.

    Returns
    -------
    int
        Zero on success, and one when the page directory is missing.
    """
    ap = argparse.ArgumentParser(description="Link the cross-reference markers in the generated API pages.")
    ap.add_argument("directory", nargs="?", type=Path, default=API_DIR, help="directory of generated pages")
    ap.add_argument("--verbose", action="store_true", help="name every unresolved target")
    args = ap.parse_args(argv)

    if not args.directory.is_dir():
        print(f"resolve_roles: no such directory {args.directory}", file=sys.stderr)
        return 1

    inv = load_inventory()
    anchors = collect_anchors(args.directory)
    tally: Counter[str] = Counter()
    changed = 0
    for page in sorted(args.directory.glob("*.qmd")):
        changed += rewrite_page(page, inv, tally, anchors)

    unresolved = sorted((k.split(":", 1)[1], n) for k, n in tally.items() if k.startswith("unresolved:"))
    print(
        f"resolve_roles: {tally['linked']} linked, {tally['plain']} left as code "
        f"({len(unresolved)} undocumented targets, {tally['no-heading']} of them documented "
        f"without a heading), {tally['unlinked']} dead summary links dropped, "
        f"in {changed} pages"
    )
    shown = unresolved if args.verbose else unresolved[:REPORT_LIMIT]
    for target, count in shown:
        print(f"  undocumented: {target} ({count})")
    if len(shown) < len(unresolved):
        print(f"  ... and {len(unresolved) - len(shown)} more; pass --verbose to list them")
    if not inv.uri_of and tally["plain"]:
        #  Every marker was left as code because there was nothing to match it against.
        #  Say so: an empty inventory means the quartodoc build has not run, or it failed.
        print(
            f"resolve_roles: {INVENTORY.name} lists no objects, so no marker could be linked",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
