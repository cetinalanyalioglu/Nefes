#!/usr/bin/env python3
"""Check Nefes prose against the seven house writing rules.

The rules are recorded in ``cetinalanyalioglu/technical-writing-rules``.  Three of them are
mechanical, given that the source is written one sentence per line: the sentence-length limit
(rule 1), the vertical-list threshold (rule 5), and the ban on repeated sentence openings
(rule 7).  The remaining four are review matters, so this script only surfaces candidates for
them: figurative language (rule 2), competing terms for one concept (rule 3), and unassignable
passives (rule 4).  Rule 6, which asks that connectives be kept, has no mechanical form; the
script reports the connective density per file so that a stripped section is visible.

The script reads three kinds of source.  Markdown and Quarto files are read as prose, minus the
fenced code, the display equations, and the tables.  Notebooks contribute their Markdown cells.
Python files contribute their docstrings and their comments, split so that the rules can bind
where the rule set says they bind.  The extended discussion of a module or class docstring takes
the full sentence-length treatment, whereas a parameter description does not.  Since Python prose
is column-wrapped, the wrapped lines are rejoined before any sentence is measured.

Main entry points: :func:`check_paths` returns the findings for a set of files, and :func:`main`
renders them for the terminal.

A *violation* is mechanical and must be zero; a *candidate* is a line for a human to judge.  The
corpus currently reports zero violations and a standing set of candidates, every one of which has
been reviewed and cleared for the reason below.  Re-review a candidate only if the text around it
changes.

- Rule 1 candidates are sentences under the 40-word ceiling that carry two clause-joining marks.
  Rule 6 permits a colon or a semicolon joining two clauses of a single claim, so a mark count
  alone does not make a chain.
- Rule 2 candidates are literal or established usage: total pressure genuinely is lost, a branch
  in the code genuinely is concealed, a notebook cell genuinely is not displayed, and ``spine``
  and ``flavor`` survive where they name ``build_spine`` and ``test_flavor_round_trip``.
- Rule 4 candidates are the impersonal voice of a derivation, a prescriptive instruction whose
  actor is the reader, or a statement whose actor is the document.  Rule 4 exempts all three.
- Rule 5 candidates are bare series of nouns and document roadmaps, which rule 5 keeps in prose.

Examples
--------
Check the theory documents and print one line per finding::

    python docs/_scripts/prose_check.py docs/theory

Check everything in scope and print only the per-file statistics::

    python docs/_scripts/prose_check.py --summary nefes docs examples
"""

from __future__ import annotations

import argparse
import ast
import io
import json
import re
import statistics
import sys
import tokenize
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator, Sequence

# Rule 1: the median to aim for and the ceiling that must not be crossed.
TARGET_MEDIAN = 22
SENTENCE_CEILING = 40

# Rule 1: a sentence carrying this many clause-joining marks is a candidate chain.
CHAIN_MARKS = 2

# Rule 5: a series needs this many items, each at least this long, to warrant a vertical list.
SERIES_MIN_ITEMS = 3
SERIES_MIN_WORDS = 5

# Rule 7: this many consecutive openings of the same shape is a violation.
OPENING_RUN = 3

# Rule 7: openings that count as interchangeable, because they carry no subject of their own.
BARE_OPENINGS = frozenset({"the", "a", "an", "this", "that", "these", "those"})

# Rule 6: the connectives that carry an argument, counted per hundred words.
CONNECTIVES = (
    "hence",
    "therefore",
    "thus",
    "whereas",
    "since",
    "because",
    "so that",
    "in which case",
    "however",
    "although",
    "though",
    "while",
    "unless",
    "if",
    "then",
    "consequently",
    "accordingly",
    "conversely",
    "moreover",
    "furthermore",
    "nevertheless",
    "yet",
    "insofar",
    "provided",
    "given that",
    "for this reason",
    "it follows",
    "that is why",
)

# Rule 2: figurative words and phrases that stand for a statement which can be made directly.
# Each entry is matched as a word-boundary regular expression against the lower-cased sentence.
FIGURATIVE = (
    # The five drawn from the trial that produced the rule set.
    r"cheap side of the curve",
    r"flat landscape",
    r"a hair (past|above|below|beyond|short)",
    r"taken on faith",
    r"on which everything else rests",
    # Cost and reward stated as money.
    r"\bcheap(er|ly)?\b",
    r"\bexpensive(ly)?\b",
    r"\bpays? (for|off|its way)\b",
    r"\bbuys?\b",
    r"\bcosts? nothing\b",
    r"\bfree lunch\b",
    r"\bat no charge\b",
    r"\bworth (it|the)\b",
    # Structure stated as building or anatomy.
    r"\bbackbone\b",
    r"\bcornerstone\b",
    r"\bfoundation(al)?\b",
    r"\bscaffold(ing)?\b",
    r"\bskeleton\b",
    r"\banatomy\b",
    r"\bheart of\b",
    r"\bat the heart\b",
    r"\bbeating heart\b",
    r"\bglue\b",
    r"\bplumbing\b",
    r"\bmachinery\b",
    r"\bworkhorse\b",
    r"\bmoving parts\b",
    r"\bknobs?\b",
    r"\blevers?\b",
    r"\bdials?\b",
    # Landscape and travel.
    r"\blandscape\b",
    r"\bterrain\b",
    r"\bjourney\b",
    r"\broad ?map\b",
    r"\bavenue\b",
    r"\bdown the line\b",
    r"\bcomes? into play\b",
    r"\bin the same vein\b",
    # Perception, cognition, and volition attributed to code or to mathematics.
    r"\b(solver|code|kernel|assembler|routine|model|method|scheme|network|equation|residual|"
    r"jacobian|iteration|package|nefes)\b[^.]{0,40}?\b"
    r"(sees|saw|knows|knew|believes|thinks|wants|wishes|hopes|cares|worries|prefers|likes|"
    r"dislikes|remembers|forgets|understands|notices|realis|realiz|is happy|is unhappy|"
    r"is content|is willing|refuses|agrees|expects to see|feels)",
    r"\bhand-wav",
    r"\bhandwav",
    # Violence, struggle, and failure stated figuratively.
    r"\bblows? up\b",
    r"\bblow-?up\b",
    r"\bexplodes?\b",
    r"\bkills?\b",
    r"\bdies?\b",
    r"\bdead\b",
    r"\bsuffers?\b",
    r"\bhurts?\b",
    r"\bpainful\b",
    r"\bpain\b",
    r"\bdefeat(ed|s)?\b",
    r"\bfights?\b",
    r"\bbattles?\b",
    r"\bwrestl",
    r"\btames?\b",
    r"\bbreaks? down\b",
    r"\bfalls? apart\b",
    r"\bfalls? over\b",
    r"\bchokes? on\b",
    r"\bstumbles?\b",
    r"\btraps?\b",
    r"\bpitfalls?\b",
    r"\bcatch(es)?\b",
    r"\bgotcha",
    # Idiom.
    r"\bboils? down\b",
    r"\bunder the hood\b",
    r"\bout of the box\b",
    r"\bhand in hand\b",
    r"\bbird'?s.eye\b",
    r"\brule of thumb\b",
    r"\bball ?park\b",
    r"\bshoehorn",
    r"\bbakes? in\b",
    r"\bbaked ?-?in\b",
    r"\bhard-?wired\b",
    r"\bsweeps? under\b",
    r"\btip of the iceberg\b",
    r"\blion'?s share\b",
    r"\bchicken-and-egg\b",
    r"\bcatch-?22\b",
    r"\bsilver bullet\b",
    r"\blow-hanging fruit\b",
    r"\bapples to apples\b",
    r"\bswings? and roundabouts\b",
    r"\bthe elephant in\b",
    r"\bmagic(al|ally)?\b",
    r"\bblack ?box\b",
    r"\bby hand\b",
    r"\bon the fly\b",
    r"\bin the wild\b",
    r"\bfor free\b",
    r"\bcomes? for free\b",
    r"\bin one shot\b",
    r"\bin one go\b",
    r"\bstraight away\b",
    r"\bof course\b",
    r"\bas it happens\b",
    r"\bat the end of the day\b",
    r"\bthe story\b",
    r"\bthe narrative\b",
    r"\bnarrative\b",
    r"\bflavou?rs?\b",
    r"\btastes?\b",
    r"\bsmells?\b",
    r"\bcousins?\b",
    r"\bsiblings?\b",
    r"\bfamily of\b",
    r"\bmarriage\b",
    r"\bmarries\b",
    r"\bborn\b",
    r"\bbirth\b",
    r"\becosystem\b",
    r"\bumbrella\b",
    r"\bbuckets?\b",
    r"\bbaskets?\b",
    r"\bgut\b",
    r"\bsanity\b",
    r"\bsane\b",
    r"\bhonest\b",
    r"\bnasty\b",
    r"\bugly\b",
    r"\bugliness\b",
    r"\bbeautiful\b",
    r"\belegant(ly)?\b",
    r"\bgraceful(ly)?\b",
    r"\bnaive(ly)?\b",
    r"\blives? (in|on|under|at|inside)\b",
    r"\blives\b",
    r"\bowes?\b",
    r"\bowed\b",
    r"\bborrows?\b",
    r"\bearns?\b",
    r"\bdeserves?\b",
    r"\bwins?\b",
    r"\bloses?\b",
    r"\bcheats?\b",
    r"\bhides?\b",
    r"\bhidden\b",
    r"\bexposes?\b",
    r"\bwatch(es)? (out|for)\b",
    r"\bkeeps? an eye\b",
    r"\bpicks? up\b",
    r"\bhands? (over|back|off)\b",
    r"\bwalks? (the|through|over)\b",
    r"\bmarch(es)?\b",
    r"\bcrawls?\b",
    r"\bracing\b",
    r"\bslides?\b",
    r"\bdrifts? (away|off)\b",
    r"\bwinds? (up|down)\b",
    r"\bunwinds?\b",
    r"\bspins?\b",
    r"\bsits? (just|at|on|near)\b",
    r"\bcarries? the\b",
    r"\bbrings? (in|to bear)\b",
    r"\bthrows? (away|out)\b",
    r"\bdrops? (out|in)\b",
    r"\bpushes?\b",
    r"\bpulls?\b",
    r"\bdrags?\b",
    r"\bfeeds? (in|into|back)\b",
    r"\bstarves?\b",
    r"\bswallows?\b",
    r"\bdigests?\b",
    r"\bbreath",
)

# Rule 2: matches that the domain makes literal.  Checked before a figurative match is reported.
FIGURATIVE_EXEMPT = (
    # A nozzle really does choke, a duct really does have a neck, and a face is a finite-volume face.
    r"chokes? on the\b",
    # Physical pushing and pulling of a fluid, and physical feeding of a manifold.
    r"press(ure|ures) (push|pull)",
    r"feeds? (the )?(flame|burner|manifold|plenum|duct|line|network|combustor)",
    r"fuel feeds?",
    # A breathing name: the package is named for the Turkish word for breath.
    r"nefes",
    # A dead leg, a dead-water corner, a dead volume and a dead end are named parts of a piping or
    # duct system, and frequency pulling is established thermoacoustic vocabulary.
    r"dead[- ](leg|water|volume|end)",
    r"frequency pull",
    # A one-parameter family of solutions is standard mathematics, not a kinship metaphor.
    r"one-parameter family",
    # An edge carries its state vector, and a symbol carries its meaning: the fixed term for both.
    r"\bcarr(y|ies|ied) (the|its|one|a|no|an)\b",
)

# Rule 4: an auxiliary followed by a participle is a candidate passive.
PASSIVE = re.compile(
    r"\b(is|are|was|were|be|been|being|gets?|got)\s+"
    r"(?:\w+ly\s+)?"
    r"(\w+(?:ed|en|wn|de|ne|nt|lt|pt|ft|it|st|ut|ght|ain|ken|ven|zen|sen|ten|led|red))\b"
)

# Rule 4: participles whose auxiliary form is not a passive, or is a fixed term.
PASSIVE_EXEMPT = frozenset(
    {
        "based",
        "limited",
        "related",
        "interested",
        "supposed",
        "used",
        "able",
        "unable",
        "different",
        "present",
        "absent",
        "consistent",
        "sufficient",
        "convenient",
        "convergent",
        "divergent",
        "equivalent",
        "independent",
        "dependent",
        "adjacent",
        "incident",
        "constant",
        "significant",
        "relevant",
        "important",
        "silent",
        "excellent",
        "apparent",
        "transparent",
        "coherent",
        "inherent",
        "distinct",
        "exact",
        "compact",
        "correct",
        "direct",
        "strict",
        "explicit",
        "implicit",
        "unit",
        "split",
        "best",
        "worst",
        "just",
        "robust",
        "lost",
        "most",
        "smallest",
        "largest",
        "highest",
        "lowest",
        "closest",
        "nearest",
        "cheapest",
        "certain",
        "plain",
        "again",
        "main",
        "wide",
        "side",
        "outside",
        "inside",
        "made",
        "done",
        "gone",
        "known",
        "shown",
        "given",
        "taken",
        "written",
        "driven",
        "seen",
        "found",
        "held",
        "left",
        "meant",
        "sent",
        "spent",
        "built",
        "kept",
        "swept",
        "set",
        "put",
        "cut",
        "let",
        "met",
    }
)

# Rule 3: groups of words that name one concept, with the fixed term first.  Each group has been
# checked against the identifiers in ``nefes``, because a name already fixed by the code takes precedence.
TERM_GROUPS: tuple[tuple[str, ...], ...] = (
    # The code names the variable set of a frequency-domain matrix ``basis`` (``FreqMatrix.basis``).
    ("basis", "flavor", "flavour"),
    # The code names the per-element sign of an edge ``orient`` (the orientation factor).  A drawn
    # arrow in a figure is a different thing, and keeps its own name.
    ("orientation", "reference direction", "edge direction"),
    # No identifier fixes the operation of exchanging an edge's tail and head.  Negating a number
    # is arithmetic rather than that operation, so it is not a competing term.
    ("reverse", "flip"),
    # No identifier fixes the act of stepping a solution along a parameter.
    ("continuation", "march"),
    # The perturbation layer resolves the organized departure from the mean.
    ("fluctuation", "disturbance", "wobble"),
)

# Sentence splitting: abbreviations that end in a full stop without ending a sentence.
ABBREVIATIONS = (
    "e.g",
    "i.e",
    "cf",
    "etc",
    "vs",
    "viz",
    "Fig",
    "Figs",
    "Eq",
    "Eqs",
    "Sec",
    "Secs",
    "Ref",
    "Refs",
    "Tab",
    "Ch",
    "App",
    "no",
    "No",
    "al",
    "Dr",
    "Mr",
    "Ms",
    "Prof",
    "St",
    "approx",
    "resp",
    "ca",
    "Nos",
)

_ABBREV_GUARD = re.compile(r"\b(" + "|".join(re.escape(a) for a in ABBREVIATIONS) + r")\.")
_SENTENCE_SPLIT = re.compile(r"(?<=[.?!])[\"')\]]*\s+(?=[A-Z\$\*“\"(\[`])")

# Stand-in for a full stop that does not end a sentence, restored after the split.
_DOT = "\x00"

_FENCE = re.compile(r"^\s*(```|~~~|:::)")
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s")
_LIST_ITEM = re.compile(r"^\s*([-*+]|\d+[.)])\s+")
_TABLE = re.compile(r"^\s*\|")
_TABLE_RULE = re.compile(r"^\s*[|:\- ]+$")
_BLOCKQUOTE = re.compile(r"^\s*>")
_DIRECTIVE = re.compile(r"^\s*(\{|<|\[|!\[|@|:)")
_GLOSS = re.compile(r"^\s*(where|with|in which|here)\b", re.IGNORECASE)
_DISPLAY_MATH = re.compile(r"^\s*\$\$")
_ATTR = re.compile(r"\{[^{}]*\}\s*$")

_INLINE_MATH = re.compile(r"\$[^$\n]+\$")
_INLINE_CODE = re.compile(r"`[^`\n]+`")
_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_REF_ROLE = re.compile(r":\w+:`~?([^`]*)`")
_CITE = re.compile(r"\[?@[\w:+-]+\]?")
_EMPH = re.compile(r"[*_]{1,3}")
_HTML = re.compile(r"<[^>]+>")

DOC_SECTIONS_LIST = frozenset(
    {
        "Parameters",
        "Returns",
        "Yields",
        "Receives",
        "Other Parameters",
        "Raises",
        "Warns",
        "Warnings",
        "Attributes",
        "Methods",
        "See Also",
        "References",
        "Examples",
    }
)
_DOC_SECTION = re.compile(r"^\s*([A-Z][A-Za-z ]+)\s*$")
_DOC_UNDERLINE = re.compile(r"^\s*-{3,}\s*$")


@dataclass(frozen=True)
class Line:
    """One source line, classified and normalised for counting."""

    path: str
    lineno: int
    raw: str
    kind: str  # prose | list | gloss | heading | table | code | math | blank | other
    text: str  # normalised, math and code collapsed to single tokens
    scope: str = "body"  # body | summary | paramlist | comment


@dataclass
class Finding:
    """One rule violation or candidate, anchored to a source line."""

    rule: int
    path: str
    lineno: int
    message: str
    excerpt: str
    hard: bool = True

    def render(self) -> str:
        mark = "" if self.hard else "?"
        return f"{self.path}:{self.lineno}: rule {self.rule}{mark}: {self.message}\n    {self.excerpt}"


@dataclass
class FileStats:
    """Per-file sentence statistics, which give the done signal for rule 1."""

    path: str
    sentences: int = 0
    words: int = 0
    lengths: list[int] = field(default_factory=list)
    connectives: int = 0

    @property
    def median(self) -> float:
        return statistics.median(self.lengths) if self.lengths else 0.0

    @property
    def longest(self) -> int:
        return max(self.lengths) if self.lengths else 0

    @property
    def connective_density(self) -> float:
        return 100.0 * self.connectives / self.words if self.words else 0.0

    @property
    def in_target(self) -> bool:
        return not self.lengths or (self.median <= TARGET_MEDIAN + 2 and self.longest <= SENTENCE_CEILING)


def normalise(text: str) -> str:
    """Collapse math, code, links, and markup so that a word count means words of prose."""
    text = _REF_ROLE.sub(r"\1", text)
    text = _LINK.sub(r"\1", text)
    text = _INLINE_MATH.sub("X", text)
    text = _INLINE_CODE.sub("X", text)
    text = _CITE.sub("X", text)
    text = _HTML.sub("", text)
    text = _ATTR.sub("", text)
    text = _EMPH.sub("", text)
    return text.strip()


def split_sentences(text: str) -> list[str]:
    """Split a line into sentences, holding abbreviations together."""
    guarded = _ABBREV_GUARD.sub(lambda m: m.group(1) + _DOT, text)
    parts = _SENTENCE_SPLIT.split(guarded)
    return [p.replace(_DOT, ".").strip() for p in parts if p.strip()]


def word_count(text: str) -> int:
    return len([w for w in re.split(r"\s+", text) if re.search(r"[A-Za-z0-9]", w)])


def classify_markdown(path: str, source: str, scope: str = "body") -> list[Line]:
    """Classify every line of a Markdown or Quarto source."""
    out: list[Line] = []
    in_fence = False
    in_math = False
    in_frontmatter = False
    # The kind of the most recent line that was neither blank nor markup, so that a gloss can be
    # recognised across the blank line that usually follows a display equation.
    last_solid = ""
    lines = source.split("\n")
    for i, raw in enumerate(lines, start=1):
        if i == 1 and raw.strip() == "---":
            in_frontmatter = True
            out.append(Line(path, i, raw, "other", "", scope))
            continue
        if in_frontmatter:
            if raw.strip() in {"---", "..."}:
                in_frontmatter = False
            out.append(Line(path, i, raw, "other", "", scope))
            continue
        if _FENCE.match(raw):
            in_fence = not in_fence
            out.append(Line(path, i, raw, "code", "", scope))
            continue
        if in_fence:
            out.append(Line(path, i, raw, "code", "", scope))
            continue
        if _DISPLAY_MATH.match(raw):
            # A one-line $$...$$ opens and closes on the same line.
            if raw.strip().count("$$") < 2:
                in_math = not in_math
            out.append(Line(path, i, raw, "math", "", scope))
            last_solid = "math"
            continue
        if in_math:
            out.append(Line(path, i, raw, "math", "", scope))
            last_solid = "math"
            continue
        if not raw.strip():
            out.append(Line(path, i, raw, "blank", "", scope))
            continue
        if _HEADING.match(raw):
            out.append(Line(path, i, raw, "heading", normalise(raw.lstrip("# ")), scope))
            continue
        if _TABLE.match(raw) or _TABLE_RULE.match(raw):
            out.append(Line(path, i, raw, "table", "", scope))
            continue
        body = raw
        kind = "prose"
        if _LIST_ITEM.match(raw):
            kind = "list"
            body = _LIST_ITEM.sub("", raw)
        elif _BLOCKQUOTE.match(raw):
            kind = "other"
        elif _DIRECTIVE.match(raw.strip()) and not raw.strip().startswith("["):
            kind = "other"
        text = normalise(body)
        if not text:
            kind = "other"
        elif kind == "prose" and _GLOSS.match(text) and last_solid == "math":
            kind = "gloss"
        out.append(Line(path, i, raw, kind, text, scope))
        if kind in {"prose", "list", "gloss", "heading", "table"}:
            last_solid = kind
    return out


def classify_notebook(path: str, source: str) -> list[Line]:
    """Classify the Markdown cells of a notebook, keeping a stable cell-relative line number."""
    nb = json.loads(source)
    out: list[Line] = []
    for c_index, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "markdown":
            continue
        text = "".join(cell.get("source", []))
        for line in classify_markdown(f"{path}#cell{c_index}", text):
            out.append(line)
    return out


# Python prose is wrapped to a column, so a sentence spans several source lines.  These mark the
# lines that must never be joined to a neighbour: a list item, a doctest, an indented literal
# block, or a table row.
_NO_JOIN = re.compile(r"^\s*([-*+]|\d+[.)]|>>>|\.\.\.|\||=+\s*$|~+\s*$)")


def _join_wrapped(lines: list[Line]) -> list[Line]:
    """Rejoin column-wrapped prose lines into one logical line per paragraph.

    A blank line, a heading, a list item, a doctest, or a deeper indent ends a paragraph.  The
    joined line keeps the line number of its first source line, so a finding still points at the
    place to edit.
    """
    out: list[Line] = []
    run: list[Line] = []

    def flush() -> None:
        if not run:
            return
        head = run[0]
        text = " ".join(ln.text for ln in run if ln.text)
        out.append(Line(head.path, head.lineno, head.raw, head.kind, text, head.scope))
        run.clear()

    base_indent = None
    for ln in lines:
        joinable = ln.kind == "prose" and ln.text and not _NO_JOIN.match(ln.raw)
        indent = len(ln.raw) - len(ln.raw.lstrip()) if ln.raw.strip() else -1
        if joinable and (base_indent is None or indent == base_indent):
            if base_indent is None:
                base_indent = indent
            run.append(ln)
            continue
        flush()
        base_indent = None
        if joinable:
            base_indent = indent
            run.append(ln)
        else:
            out.append(ln)
    flush()
    return out


def _docstring_lines(path: str, doc: str, first_line: int) -> list[Line]:
    """Split a docstring into its summary, its list bodies, and its extended discussion."""
    out: list[Line] = []
    raw_lines = doc.expandtabs().split("\n")
    scope = "summary"
    seen_blank = False
    i = 0
    while i < len(raw_lines):
        raw = raw_lines[i]
        section = _DOC_SECTION.match(raw)
        if section and i + 1 < len(raw_lines) and _DOC_UNDERLINE.match(raw_lines[i + 1]):
            scope = "paramlist" if section.group(1).strip() in DOC_SECTIONS_LIST else "body"
            out.append(Line(path, first_line + i, raw, "heading", "", scope))
            out.append(Line(path, first_line + i + 1, raw_lines[i + 1], "other", "", scope))
            i += 2
            continue
        if scope == "summary" and not raw.strip():
            seen_blank = True
        elif scope == "summary" and seen_blank:
            scope = "body"
        for line in classify_markdown(path, raw, scope):
            out.append(Line(path, first_line + i, line.raw, line.kind, line.text, scope))
        i += 1
    return out


def classify_python(path: str, source: str) -> list[Line]:
    """Classify the docstrings and the comments of a Python source."""
    out: list[Line] = []
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return out
    comments: list[Line] = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        doc = ast.get_docstring(node, clean=True)
        if not doc:
            continue
        body = node.body[0]
        start = getattr(body, "lineno", 1)
        out.extend(_join_wrapped(_docstring_lines(path, doc, start)))
    try:
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type != tokenize.COMMENT:
                continue
            text = tok.string.lstrip("#").strip()
            if not text or text.startswith(("type:", "noqa", "pylint", "fmt:", "!", "-*-")):
                continue
            comments.append(Line(path, tok.start[0], tok.string, "prose", normalise(text), "comment"))
    except (tokenize.TokenError, IndentationError):
        pass
    out.extend(_join_comment_runs(comments))
    out.sort(key=lambda ln: (ln.lineno, ln.scope))
    return out


def _join_comment_runs(comments: list[Line]) -> list[Line]:
    """Join a block of consecutive comment lines, which together carry one wrapped sentence."""
    out: list[Line] = []
    run: list[Line] = []

    def flush() -> None:
        if not run:
            return
        head = run[0]
        out.append(Line(head.path, head.lineno, head.raw, "prose", " ".join(ln.text for ln in run), "comment"))
        run.clear()

    for ln in comments:
        if run and ln.lineno == run[-1].lineno + 1 and not _NO_JOIN.match(ln.text):
            run.append(ln)
            continue
        flush()
        run.append(ln)
    flush()
    return out


def _count_chain_marks(sentence: str) -> int:
    """Count the marks that join an independent clause to another."""
    marks = sentence.count(";")
    marks += len(re.findall(r"\s[—-]{1,2}\s", sentence))
    marks += len(re.findall(r",\s+(and|so|but|yet|or)\s+\w", sentence, re.IGNORECASE))
    return marks


# Rule 5: words that open a subordinate clause, whose trailing comma does not begin a series.
SUBORDINATORS = (
    "in|when|if|for|since|because|although|though|while|after|before|given|with|under|once|where|"
    "as|by|to|on|at|from|unless|whereas|whether|having|taken|written|seen|instead|rather|beyond|"
    "throughout|within|without|despite|absent|should|were|had|hence|therefore|thus|then|so"
)
_LEADING_CLAUSE = re.compile(rf"^({SUBORDINATORS})\b[^,]{{0,90}},\s+", re.IGNORECASE)

# Rule 5: a roadmap sentence stays in prose, so it is not a candidate for a vertical list.
_PARENTHESIS = re.compile(r"\([^()]*\)")

_ROADMAP = re.compile(r"^(this|the) (document|section|page|chapter|notebook|module|guide)\b", re.IGNORECASE)


def _series_items(sentence: str) -> list[str]:
    """Split a sentence on the marks a series uses, so its items can be measured."""
    if _ROADMAP.match(sentence):
        return []
    core = re.split(r":\s", sentence, maxsplit=1)[-1]
    core = _LEADING_CLAUSE.sub("", core)
    # A series inside a parenthesis is an aside, not the sentence's own enumeration.
    core = _PARENTHESIS.sub("X", core)
    if ";" in core:
        return [p.strip() for p in core.split(";") if p.strip()]
    if re.search(r",\s+(and|or)\s+", core):
        head, tail = re.split(r",\s+(?:and|or)\s+", core, maxsplit=1)
        return [p.strip() for p in head.split(",") if p.strip()] + [tail.strip()]
    return []


def _first_word(text: str) -> str:
    """The opening word of a sentence, or "" for a hard-wrapped continuation line."""
    m = re.match(r"[\"'“(\[]*([A-Za-z][\w'-]*)", text)
    if not m:
        return ""
    # A fragment that opens in lower case continues the previous line rather than starting a
    # sentence, so it carries no opening of its own.
    word = m.group(1)
    return word.lower() if word[0].isupper() else ""


def _figurative_hits(sentence: str) -> list[str]:
    low = sentence.lower()
    for exempt in FIGURATIVE_EXEMPT:
        if re.search(exempt, low):
            return []
    return [pat for pat in FIGURATIVE if re.search(pat, low)]


def _passive_hits(sentence: str) -> list[str]:
    hits = []
    for m in PASSIVE.finditer(sentence):
        participle = m.group(2).lower()
        if participle in PASSIVE_EXEMPT:
            continue
        hits.append(m.group(0))
    return hits


def check_lines(lines: Sequence[Line], rules: set[int]) -> tuple[list[Finding], FileStats]:
    """Apply the rules to one file's classified lines."""
    path = lines[0].path.split("#")[0] if lines else "<none>"
    stats = FileStats(path=path)
    findings: list[Finding] = []

    for ln in lines:
        if ln.kind in {"code", "math", "table", "blank", "other", "heading"}:
            continue
        sentences = split_sentences(ln.text)
        binds_length = ln.scope in {"body", "summary"} and ln.kind in {"prose", "list"}
        for sentence in sentences:
            n = word_count(sentence)
            if not n:
                continue
            if binds_length:
                stats.sentences += 1
                stats.words += n
                stats.lengths.append(n)
                low = sentence.lower()
                stats.connectives += sum(1 for c in CONNECTIVES if re.search(rf"\b{re.escape(c)}\b", low))

            if 1 in rules and binds_length and ln.kind != "gloss":
                if n > SENTENCE_CEILING:
                    findings.append(
                        Finding(1, ln.path, ln.lineno, f"{n} words, ceiling is {SENTENCE_CEILING}", sentence[:150])
                    )
                elif _count_chain_marks(sentence) >= CHAIN_MARKS and n > TARGET_MEDIAN:
                    findings.append(
                        Finding(
                            1,
                            ln.path,
                            ln.lineno,
                            f"{_count_chain_marks(sentence)} clause-joining marks in {n} words",
                            sentence[:150],
                            hard=False,
                        )
                    )

            if 5 in rules and ln.kind == "prose" and ln.scope in {"body", "summary"}:
                items = _series_items(sentence)
                long_items = [it for it in items if word_count(it) >= SERIES_MIN_WORDS]
                if len(items) >= SERIES_MIN_ITEMS and len(long_items) >= SERIES_MIN_ITEMS:
                    findings.append(
                        Finding(
                            5,
                            ln.path,
                            ln.lineno,
                            f"{len(long_items)} clause-carrying items in one line; use a vertical list",
                            sentence[:150],
                            hard=False,
                        )
                    )

            if 2 in rules:
                hits = _figurative_hits(sentence)
                if hits:
                    findings.append(
                        Finding(
                            2,
                            ln.path,
                            ln.lineno,
                            "figurative: " + ", ".join(h.strip("\\b") for h in hits[:3]),
                            sentence[:150],
                            hard=False,
                        )
                    )

            if 4 in rules and ln.scope in {"body", "comment"}:
                hits = _passive_hits(sentence)
                if len(hits) >= 2 or (hits and word_count(sentence) <= 14):
                    findings.append(
                        Finding(
                            4,
                            ln.path,
                            ln.lineno,
                            "passive without a named actor: " + ", ".join(hits[:3]),
                            sentence[:150],
                            hard=False,
                        )
                    )

    if 7 in rules:
        findings.extend(_check_openings(lines))
    if 3 in rules:
        findings.extend(_check_terms(lines))
    return findings, stats


def _check_openings(lines: Sequence[Line]) -> list[Finding]:
    """Rule 7: no more than two consecutive prose lines may open the same way."""
    findings: list[Finding] = []
    block: list[Line] = []

    def flush(block: list[Line]) -> None:
        if len(block) < OPENING_RUN:
            return
        words = [_first_word(ln.text) for ln in block]
        run_start = 0
        for i in range(1, len(block) + 1):
            same = i < len(block) and words[i] == words[run_start] and words[i]
            if not same:
                length = i - run_start
                if length >= OPENING_RUN:
                    findings.append(
                        Finding(
                            7,
                            block[run_start].path,
                            block[run_start].lineno,
                            f'{length} consecutive sentences open with "{words[run_start]}"',
                            " / ".join(ln.text[:45] for ln in block[run_start:i]),
                        )
                    )
                run_start = i
        run_start = 0
        for i in range(1, len(block) + 1):
            bare = i < len(block) and words[i] in BARE_OPENINGS
            if not bare:
                length = i - run_start
                if length >= OPENING_RUN and all(w in BARE_OPENINGS for w in words[run_start:i]):
                    findings.append(
                        Finding(
                            7,
                            block[run_start].path,
                            block[run_start].lineno,
                            f"{length} consecutive sentences open with an article or a demonstrative",
                            " / ".join(ln.text[:45] for ln in block[run_start:i]),
                        )
                    )
                run_start = i if i >= len(block) or words[i] not in BARE_OPENINGS else i

    for ln in lines:
        if ln.kind == "prose" and ln.scope in {"body", "summary"}:
            for s in split_sentences(ln.text):
                if word_count(s) >= 4:
                    block.append(Line(ln.path, ln.lineno, ln.raw, ln.kind, s, ln.scope))
        else:
            flush(block)
            block = []
    flush(block)
    return findings


def _check_terms(lines: Sequence[Line]) -> list[Finding]:
    """Rule 3: report a file that uses more than one term from the same group."""
    findings: list[Finding] = []
    text = "\n".join(ln.text.lower() for ln in lines if ln.text)
    for group in TERM_GROUPS:
        present = [t for t in group if re.search(rf"\b{re.escape(t.lower())}s?\b", text)]
        if len(present) >= 2:
            variants = [p for p in present if p != group[0]]
            if variants:
                findings.append(
                    Finding(
                        3,
                        lines[0].path.split("#")[0],
                        1,
                        f'competing terms for "{group[0]}": {", ".join(variants)}',
                        "fixed term is " + group[0],
                        hard=False,
                    )
                )
    return findings


def iter_sources(paths: Iterable[Path]) -> Iterator[Path]:
    """Traverse the given paths and yield every file the checker understands."""
    skip = {".git", "_freeze", "_site", "__pycache__", ".ipynb_checkpoints", ".pytest_cache"}
    for p in paths:
        if p.is_file():
            yield p
            continue
        for child in sorted(p.rglob("*")):
            if any(part in skip for part in child.parts):
                continue
            if child.is_file() and child.suffix in {".md", ".qmd", ".ipynb", ".py"}:
                # The API reference and the example gallery under docs/ are generated.
                rel = child.as_posix()
                if "docs/reference/api/" in rel or "docs/examples/" in rel:
                    continue
                yield child


def check_paths(paths: Sequence[Path], rules: set[int]) -> tuple[list[Finding], list[FileStats]]:
    """Check every understood file under ``paths`` and return findings and per-file statistics."""
    findings: list[Finding] = []
    stats: list[FileStats] = []
    for path in iter_sources(paths):
        try:
            source = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        rel = path.as_posix()
        if path.suffix == ".ipynb":
            lines = classify_notebook(rel, source)
        elif path.suffix == ".py":
            lines = classify_python(rel, source)
        else:
            lines = classify_markdown(rel, source)
        if not lines:
            continue
        f, s = check_lines(lines, rules)
        findings.extend(f)
        stats.append(s)
    return findings, stats


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="*", default=["docs", "nefes", "examples"], type=Path)
    parser.add_argument("--rules", default="1,2,3,4,5,7", help="comma-separated rule numbers to check")
    parser.add_argument("--hard-only", action="store_true", help="report only mechanical violations")
    parser.add_argument("--summary", action="store_true", help="print per-file statistics, not findings")
    parser.add_argument("--top", type=int, default=0, help="print only the N worst files")
    args = parser.parse_args(argv)

    rules = {int(r) for r in args.rules.split(",") if r.strip()}
    findings, stats = check_paths(args.paths or [Path("docs"), Path("nefes"), Path("examples")], rules)
    if args.hard_only:
        findings = [f for f in findings if f.hard]

    if args.summary:
        print(f"{'median':>7} {'longest':>8} {'sent':>6} {'conn/100w':>10}  file")
        rows = sorted(stats, key=lambda s: (-s.longest, -s.median))
        for s in rows[: args.top] if args.top else rows:
            if not s.sentences:
                continue
            flag = " " if s.in_target else "!"
            print(f"{s.median:>7.0f} {s.longest:>8} {s.sentences:>6} {s.connective_density:>10.1f} {flag} {s.path}")
    else:
        by_file: dict[str, list[Finding]] = {}
        for f in findings:
            by_file.setdefault(f.path.split("#")[0], []).append(f)
        order = sorted(by_file, key=lambda k: -len(by_file[k]))
        for path in order[: args.top] if args.top else order:
            for f in sorted(by_file[path], key=lambda f: (f.lineno, f.rule)):
                print(f.render())

    hard = sum(1 for f in findings if f.hard)
    soft = len(findings) - hard
    off_target = sum(1 for s in stats if not s.in_target)
    print(f"\n{hard} violations, {soft} candidates, {off_target}/{len(stats)} files off target", file=sys.stderr)
    return 1 if hard else 0


if __name__ == "__main__":
    raise SystemExit(main())
