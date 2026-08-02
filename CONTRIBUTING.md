# Contributing to Nefes

Thank you for considering a contribution.
This page summarizes the points to ensure a successful contribution.

## AI

The development approach in Nefes is agentic AI centered, and it is designed that way: we fully encourage usage of AI tools for further development.
The repository provides a skill (nefes-dev) for efficient agent usage.

We recommend a specification driven workflow: if you can describe, in sufficient detail, what needs to be done, what methods should be used, understand and measure the outcomes, the task of coding and the syntax involved are just chores which can be largely delegated to agentic AI with great success.
The majority of human researcher effort should go into preparing specification documents, similar to what you would need to do while hiring a contractor.
This is, from our point of view, what separates actual development from "vibe coding".
However, if you are not confident with the concepts you are working on, and would not be able to create the desired outcome provided enough time, we suggest being very cautious while developing using AI tools (at least as of today, and we should probably be grateful for that).

## Setting up

Install the package in editable mode with the development tooling, then install the commit hooks:

```bash
pip install -e ".[dev]"
pre-commit install
```

The hooks run isort, black, flake8, and nbstripout on every commit, so a commit that leaves unformatted or lint-failing code is rejected.
conda route can also be used as `conda env create -f environment.yml`.

## Running the checks

- Tests: `pytest` (configuration in `pyproject.toml`; the suite lives in `tests/`).
- Format: `black .` (line length 120).
- Lint: `flake8`.

CI repeats the lint gate and runs the suite on every push and pull request.

## Documentation

`docs/` contains the documentation.
A change that alters behaviour is complete only when the associated document changes with it; the theory lives under `docs/theory/` and the modeling guidance under `docs/reference/`.
Scientific claims should ideally come with tests: a new closure, a new validation case, or a conservation property is asserted in the suite.

## Adding an element type

The end-to-end recipe (residual id, kernel, factory, parameter descriptors, YAML round-trip, complex-step probe, docs, behavioural test) is kept in `.claude/skills/nefes-dev/SKILL.md` and applies to human contributors as much as to AI assistants.
