# Assembly

Between the element kernels and the solver sits the *assembly* layer.
It recovers each edge's full state, evaluates every residual row, and fills the sparse Jacobian by complex step, then reuses the very same rows to stamp the acoustic operator.
This document describes that layer, because its structure is what makes the "one operator" reuse of the acoustics possible and what the identification de-embedding exploits for a one-factorization inverse.
It builds on the [kernel architecture](kernel-architecture.md) and the [complex-step derivative](complex-step.qmd), and feeds the globalization of [the solver](solver.md).


## Edge-state recovery precedes the residuals {#sec-assembly-recovery}

A residual row reads not the carried variables directly but the *recovered* edge state: density, velocity, temperature, sound speed, Mach number, and stagnation quantities.
Every residual evaluation is therefore preceded by a recovery pass, which fills a per-edge state table from the carried variables and the closure (see [state and recovery](../theory/state-and-recovery.qmd)).
This ordering is a small dependency graph: recovery reads the carried variables and writes the state table, and the residual rows read the state table.
Isolating recovery as a distinct pass keeps the closure confined to one place, so an element row reads only the state the gas model produced, never the model itself.
It also lets the recovery apply its complex-step splice once per edge, rather than inside every row that uses the result.

## The fixed row split {#sec-assembly-split}

Two blocks partition the assembled system, and neither block's size depends on the flow direction, which realizes *discovery over prescription* structurally (see [equation structure](../theory/equation-structure.md#sec-eqstruct-fixed-split)).
An *algebraic* block holds each element's mass balance and pressure-type relations, one mass row and its jump conditions per element, evaluated by the node kernels.
A *transport* block holds one smoothly-upwinded advection row per carried scalar per edge, being total enthalpy always plus any mixture fractions, evaluated by the donor-and-upwind kernel.
That split is fixed: an edge always carries its transport rows and an element always carries its algebraic rows, whichever way the gas flows.
Hence the residual vector and the Jacobian keep their dimension as the solver reverses flows, or discovers them from rest.
Since the algebraic rows plus the transport rows equal the unknowns, the count is square by construction, which is what lets Newton's method operate without the system ever becoming over- or under-determined.

## The sparse Jacobian by complex step {#sec-assembly-jacobian}

The Jacobian is sparse, because a residual row depends only on the edges local to it.
An algebraic row depends on the edges incident to its element, and a transport row on its own edge together with every edge sharing one of its endpoint elements, through the mass-weighted donor mix.
Capturing that sparsity pattern once, from the network connectivity, the assembly then fills the nonzero entries by complex step.
It seeds one column of unknowns at a time with an imaginary perturbation, evaluates the residual in the `complex128` specialization, and reads the derivative from the imaginary parts of the affected rows.
Because the pattern is fixed and the fill is exact, the Jacobian is assembled without any hand-derived derivative and without any wasted evaluation of structurally-zero entries.
This is the point at which the *exact derivatives* and *kernels over objects* principles meet the sparsity of a network: one seeded sweep per column group yields the exact sparse Jacobian.

Two economies follow from the structure of the sweep and cost nothing in exactness.
All of an edge's columns share the same unseeded state, so it is recovered once for the edge and restored by copy after each column rather than solved again.
On a reacting network that halves the closure solves the assembly performs.
A node's upwind donor value is likewise shared by every edge meeting there, so it is evaluated once per column and reused rather than recomputed for each incident edge in turn.
The difference is linear against quadratic in how many edges a node carries.

## Acoustic stamps as a low-rank layer {#sec-assembly-stamps}

The same assembled Jacobian is the base of the acoustic operator, and the unsteady physics is layered onto it rather than re-derived (see [the perturbation network](../theory/perturbation-network.md)).
Each acoustic block is a stamp on the base Jacobian $\overline{\mathbf{J}}$:

- the storage block adds finite-volume compliance and inertance through $\mathrm{i}\omega$;
- the propagation block overwrites duct-continuity rows with phase relations;
- the source block adds a flame's feedback;
- the terminal closures overwrite boundary rows with reflection relations.
Two of these stamps — the dynamic source and the transfer-matrix element — enter as a *low-rank* modification of the operator, occupying only the few rows and columns their element spans.
One consequence is that a low-rank update admits a one-factorization inverse.
The known part of the operator is factored once per frequency, and the unknown element is recovered from a measured response by a small least-squares solve on top of that single factorization.
That is the structure the [identification](../theory/identification.md) procedure uses.

Measuring a scattering or transfer matrix adds one more layer to this, and it obeys the same discipline.
The measurement turns each open terminal into a pure source, which replaces a handful of the operator's rows.
Those are the same rows at every frequency, and for the prescribed waves the same values too, since the characteristic transform they carry does not depend on frequency.
The replacements are therefore applied as sparse arithmetic on the assembled operator, rather than by rebuilding it in an editable form.
Rebuilding would cost in proportion to the whole operator for the sake of a few rows, and would come to dominate a sweep on a large network.
This is the payoff of assembling the acoustics as stamps on the mean-flow Jacobian rather than as a separate operator: the mean-flow work is done once, and both the forward acoustics and the inverse identification read it.

The globalization that turns Newton's local method into a solver robust from a cold start is [the solver](solver.md).
