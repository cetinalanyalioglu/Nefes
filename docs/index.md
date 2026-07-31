# Nefes documentation

Nefes is the *NEtwork solver for Flow, Eigenmodes, and Stability*, and Turkish for *breath*.
It models a compressible fluid system as a directed graph, and solves for its steady mean flow together with the linear fluctuations about that flow, acoustic, entropy, and scalar alike, without resolving the full three-dimensional field.
Throughout the documentation we will casually refer to the whole set of these linearized perturbations as *acoustics*, and the associated network approach as *acoustic network*.
Depending on the context, the reader should be aware that the set of perturbation variables may include entropy waves and scalar (composition) waves in addition to the regular upstream and downstream acoustic waves.
This tree is the authoritative documentation: the physics and mathematics, the numerics that realize them, and the verification and validation evidence that backs every claim.

The pages are Markdown with `$…$` math, organized into two parts plus a supporting layer.
A single symbol table ([`nomenclature.md`](nomenclature.md)) and a single bibliography ([`references.bib`](references.bib)) are shared by every document.

## Where to start

- **New to the method** — begin with the [theory overview](theory/overview.qmd): what Nefes computes, the four modeling decisions it rests on, and the scope of the current version.
- **Building a network** — the [element reference](#reference) below, then the [modeling guide](reference/modeling-guide.md) and the [annotated example index](reference/examples.md).
- **Contributing to the code** — [derivatives and smooth switches](theory/derivatives.qmd) and [the solver](theory/solver.md), which state the rules every residual must obey and the iteration that drives them.

## Part I — Theory

The physics and mathematics, each document opening with its assumptions ledger and citing or deriving every claim.

- `theory/overview.qmd` — what the method computes, the four modeling decisions, the subsonic scope.
- `theory/abstraction.md` … `theory/choking.md` — the mean-flow formulation: graph model, governing balances, state and recovery, transport, elements, well-posedness, characteristics, and emergent choking.
- `theory/thermochemistry.md` — mixture thermodynamics, chemical equilibrium, and the reacting closures.
- `theory/perturbation-network.md` — linearization about the mean flow into the frequency-domain acoustic operator.
- `theory/dynamic-sources.md` — the flame response (flame transfer function / n–τ) and compositional noise.
- `theory/analyses.md` — forced response and scattering, eigenmodes, real-frequency stability, energy budget, and the frequency-domain transfer/scattering-matrix descriptors.
- `theory/identification.md` — the inverse analysis: de-embedding an element's dynamic response from a measured network transfer matrix.
- `theory/derivatives.qmd` — the complex-step derivative and the smooth formulas that replace discontinuous switches.
- `theory/solver.md` — assembly of the residual and the sparse Jacobian, the acoustic stamps on that same operator, and the iteration that finds the operating point from rest.
- `theory/limitations.md` — scope boundaries and open ends stated plainly.

## Part II — Validation

- `validation/validation-map.md` — every physical claim mapped to the case and test that checks it.
- `validation/verification.md`, `validation/benchmarks.md` — internal consistency checks and named literature benchmarks.

## Reference

- [API reference](reference/api/index.qmd) — reference for the Python API.
- [Atomic elements](reference/atomic-elements.md) — the irreducible network elements (boundaries, area changes, losses, transport, reacting elements, manifolds), each with its residual and theory.
- [Composite elements](reference/composite-elements.md) — convenience elements that expand to a graph of atomics at build time (orifice, lossy nozzle, sudden contraction, Helmholtz resonator, Fanno pipe, tapered duct).
- `reference/parameters.md` — the named-parameter and modification API, and the sweep driver.
- `reference/modeling-guide.md` — mapping real components to network elements.
- `reference/examples.md` — annotated index of the runnable notebooks under [`examples/`](../examples/).