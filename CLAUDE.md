# Nefes — NEtwork solver for Flow, Eigenmodes, and Stability

Nefes is a compressible-flow **network** analysis tool: it models a fluid system as a
directed graph and solves for the steady mean flow (and, by design, the acoustic
behavior around it) without resolving the full 3-D field.

## Repository layout

- The repository directory is `Nefes`; the distribution/package name is `nefes`.
- The solver lives in `nefes`. Thermochemistry (NASA-Glenn/CEA species data, the compiled element-potential equilibrium kernel, and mixture properties) lives in `nefes.thermo`, together with the solver's gas-model boundary; there is a single compiled engine (numba is a hard dependency). The vendored `.inp`/`.yaml` data ship in `nefes/thermo/data`.
- `docs/` is the source of truth; `tests/` holds the suite; `examples/` holds runnable samples.

## Commands

- Environment: `conda env create -f environment.yml` (conda env `nefes`, Python 3.12) or `pip install -e .[dev]`.
- Tests: `pytest` (config in `pyproject.toml`, `testpaths = tests`).
- Format: `black .` (line length 120, configured in `pyproject.toml`).
- Lint: `flake8` (config in `.flake8`).

## Documentation

Source of truth lives under `docs/`; read it before designing, and sanity-check rather than assume it is current:

- `docs/theory/` — network abstraction, governing equations, elements, transport, choking, and the acoustic/perturbation network; also `derivatives.qmd` (complex step and the smooth replacements for switches) and `solver.md` (kernel dispatch, assembly, acoustic stamps, the Newton/continuation solver).
- `docs/reference/` — modeling guide mapping restrictions (orifices, valves, nozzles) to elements.
- `docs/validation/` — validation map, verification checks, and literature benchmarks.

When you implement, modify, or remove a feature, update the associated documentation; create one if none exists and you judge it necessary.
For plots in notebook environment, always use plotly with the bundled Nefes theme.
In all forms of documentation, including docstrings and comments, do NOT use any specific jargon (e.g. software engineering, control engineering) except for commonly known concepts/terms and when it is absolutely necessary to do so.

## Notation

Canonical symbols live in `docs/nomenclature.md`; the high-use conventions:

- Mean/base (temporal-mean) state: overbar `\overline{X}` (e.g. `\overline{c}`, `\overline{\mathbf{x}}`, `\overline{\mathbf{J}}` for the base Jacobian). Never `\bar`, and never subscript-0: numeric subscripts denote port indices (`p_0`) and would collide.
- Time-domain fluctuation: prime `X' = X - \overline{X}`.
- Complex (frequency-domain) amplitude: hat `\widehat{X}`, with `X'(t) = \Re\{\widehat{X}\,e^{\mathrm{i}\omega t}\}`.
- Section (area) averages: angle brackets `\langle X\rangle`.
- Density is `\varrho`, not `\rho`.
- Prefer frequency over angular frequency for user input and graph axes.

## Hard constraints (don't violate without explicit reason)

- All residual math must be **complex-step-safe**: smooth, complex-analytic, no `abs`/`min`/`max`/branches on the flow state. Jacobians come from complex-step differentiation. (See `nefes/assembly/smooth.py`.) Every new element kernel must get a probe in `tests/test_complex_step_safety.py` (`PROBES`); the roll-call test fails until it does, and the per-kernel sweep then checks complex-step == finite-difference across forward/reverse/near-zero/near-choke flow.
- Present scope is **subsonic** (flowing or quiescent); supersonic/shock-seeding is deferred.

## Development

- For development tasks (editing the solver, kernels, or elements; package tests; or docs), invoke the `nefes-dev` skill: it holds the development playbook (the kernel and complex-step workflow, the add-an-element recipe, the numba stale-cache trap, and where each source of truth lives). This file holds the non-negotiable rules; the skill holds the how.
- Whenever applicable, create tests. Especially for scientific implementations and claims.
- Do NOT save the output of Jupyter notebooks (filesize concerns).
- For notebooks, always prefer plotly for plotting.

## Coding style

- Use flake8 and black, line length is 120 characters.
- Numpy style docstring for all user-facing routines and classes.
- NEVER include in the docstring the historical context: e.g. previous state of codebase, an earlier bug, an improvement etc.
- Prefer explanatory comments on dedicated lines instead of appending next to a line of code, for label-like comments inline is okay.
- Inline comments should appear after two whitespaces.
- Use capital letters for absolute constants and define them before any function/class definitions in a file.
- Where appropriate (you judge), include brief "Examples" and "See also" in the docstrings.
- Mention the main routines/classes that a module aims to export in the top docstring.
- Prefer type hints where applicable; public APIs are always typed unless there is a strong reason against.

## Prose and Markdown

Applies to responses, code comments, docstrings, and Markdown (including Jupyter Markdown cells).

- Avoid excessive usage of "--" to connect sentences.
- Avoid marketing language like "first-class" to describe the codebase.
- In Markdown and LaTeX, let each sentence occupy a single line no matter how many columns it takes; the 120-column rule does not apply there.
- Documents marked as *internal documents* stay local; do not push them to the repository.

## Version control

- Do NOT include statements like "authored by ...", in the commit messages, and do NOT refer to the tool name.
- ALWAYS delete merged branches.

## Working with the user

- Keep responses short. No preamble. Get to the output.
- If a task is ambiguous, ask one clarifying question — not five.
- Do NOT assume anything if not entirely clear; you are encouraged to ask.

## TODO.md management

- Do NOT remove the titles.
- Erase completed items.
- When you add a new entry, be sure it is concise.
