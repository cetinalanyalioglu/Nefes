# Solver

Between the element equations and the converged operating point lie two layers.
An *assembly* layer recovers each edge's full state, evaluates every residual row, and fills the sparse Jacobian by complex step, then reuses the same rows to stamp the acoustic operator.
A *solve* layer drives that residual to zero from a cold start, with the scaling, damping, and continuation that Newton's method needs when it begins far from a solution.
This document describes both, since the reuse of one operator by the acoustics and the robustness of the cold start are the two properties the rest of the framework relies on.

The numerics are implemented in compiled kernels, small typed functions that evaluate an element's residual and carry its derivative seed.
Objects stay outside the iteration: an object shell builds the network, names elements, and presents results, while the state lies on the edges as plain arrays.
Each element type is identified by a small integer, so the residual kernel branches on a type tag that is constant across the flow state rather than dispatching through a hierarchy of objects.
A kernel is written once and compiled twice from the same source, in a real specialization that evaluates the residual and a complex one that carries the complex-step seed.
A change to a residual therefore changes its derivative, with no separate derivative code to keep in step.
@fig-architecture shows the split.

![The object shell assembles a network and freezes it into an immutable compiled problem, which the compiled kernel consumes to return the residual $R$ and Jacobian $J$; the shell's sparse solve and perturbation analyses drive that exchange.](figures/nefes_arch_light.svg){#fig-architecture .theme-figure}

## Edge-state recovery precedes the residuals {#sec-solver-recovery}

A residual row reads not the carried variables directly but the *recovered* edge state: density, velocity, temperature, sound speed, Mach number, and stagnation quantities.
Every residual evaluation is therefore preceded by a recovery pass, which fills a per-edge state table from the carried variables and the closure (see [state and recovery](state-and-recovery.qmd)).
Isolating recovery as a distinct pass keeps the closure confined to one place, so an element row reads only the state the gas model produced, never the model itself.
It also lets the recovery apply its complex-step splice once per edge, rather than inside every row that uses the result.
The rows themselves are partitioned into an algebraic block and a transport block, neither of whose sizes depends on the flow direction (see [equation structure](equation-structure.md#sec-eqstruct-fixed-split)).
That fixed split is what lets the solver reverse a flow, or discover it from rest, without the system changing dimension.

## The sparse Jacobian by complex step {#sec-solver-jacobian}

The Jacobian is sparse, because a residual row depends only on the edges local to it.
An algebraic row depends on the edges incident to its element, and a transport row on its own edge together with every edge sharing one of its endpoint elements, through the mass-weighted donor mix.
Capturing that sparsity pattern once, from the network connectivity, the assembly then fills the nonzero entries by complex step.
It seeds one column of unknowns at a time with an imaginary perturbation, evaluates the residual in the complex specialization, and reads the derivative from the imaginary parts of the affected rows (see [derivatives and smooth switches](derivatives.qmd)).
Because the pattern is fixed and the fill is exact, the Jacobian is assembled without any hand-derived derivative and without any wasted evaluation of structurally-zero entries.

Two economies follow from the structure of the sweep and cost nothing in exactness.
All of an edge's columns share the same unseeded state, so the assembly recovers it once for the edge and restores it by copy after each column, which halves the closure solves on a reacting network.
A node's upwind donor value is likewise evaluated once per column and reused by every edge meeting there, a saving that grows linearly rather than quadratically with the number of edges the node carries.

## Acoustic stamps as a low-rank layer {#sec-solver-stamps}

The same assembled Jacobian is the base of the acoustic operator, and the unsteady physics is layered onto it rather than re-derived (see [the perturbation network](perturbation-network.md)).
Each acoustic block is a stamp on the base Jacobian $\overline{\mathbf{J}}$:

- the storage block adds finite-volume compliance and inertance through $\mathrm{i}\omega$;
- the propagation block overwrites duct-continuity rows with phase relations;
- the source block adds a flame's feedback;
- the terminal closures overwrite boundary rows with reflection relations.

Two of these stamps, the dynamic source and the transfer-matrix element, enter as a *low-rank* modification of the operator, occupying only the few rows and columns their element spans.
One consequence is that a low-rank update admits a one-factorization inverse.
The identification factors the known part of the operator once per frequency, and recovers the unknown element from a measured response by a small least-squares solve on top of that single factorization.
That is the structure the [identification](identification.md) procedure uses.
Measuring a scattering or transfer matrix follows the same pattern, since it replaces the same few terminal rows at every frequency.
That replacement is therefore applied as sparse arithmetic on the assembled operator, rather than by rebuilding it.
The mean-flow work is thus done once, and both the forward acoustics and the inverse identification read it.

## Nondimensionalization {#sec-solver-scaling}

The network variables span many orders of magnitude, a mass flow of order unity beside a total enthalpy of order $10^5$.
Left unscaled, a residual makes a convergence tolerance meaningless and the linear algebra needlessly ill-conditioned.
The solver therefore works in nondimensional variables and residuals, scaling each unknown by a reference quantity and each residual by the reference of its own kind, given as:

$$
\widehat{\dot m} = \frac{\dot m}{\dot m_{\text{ref}}},
\quad
\widehat{p} = \frac{p}{p_{\text{ref}}},
\quad
\widehat{h}_t = \frac{h_t}{c_p T_{\text{ref}}},
$$

where the hatted quantities are the scaled unknowns and $\dot m_{\text{ref}}$, $p_{\text{ref}}$, $T_{\text{ref}}$ are the problem references.
With mass, pressure, and energy residuals each reduced to order unity, "small" means the same thing across every equation, so the convergence test is meaningful and the linear solve well conditioned.
The network carries $p_{\text{ref}}$ and $T_{\text{ref}}$, defaulting to $101325\,\mathrm{Pa}$ and $300\,\mathrm{K}$ (see [reference/parameters](../reference/parameters.md)).
Unless overridden, $\dot m_{\text{ref}}$ and $h_{\text{ref}}$ are derived at build time from the boundary specification, as the total specified inflow, an isentropic estimate from the largest boundary pressure drop, or a low-Mach fallback for a quiescent network.
During the solve the mass and enthalpy scales are re-measured from the realized inlet flows at each continuation stage, while $p_{\text{ref}}$ stays fixed.
The scaling thus follows the flow once it establishes, without collapsing at the quiescent start.

## The feed-mixing seed {#sec-solver-seed}

Newton converges from a guess lying within the region of attraction of the root.
The one quantity that can place a guess far outside it is the total enthalpy, which the network spreads across its edges while the pressure and the mass flow stay comparatively uniform.
A single uniform enthalpy is therefore an adequate start only when every edge lies near the same $h_t$.
Where they do not, the solver seeds each edge by propagating the feeds through the graph.
The mass flows are propagated first, since inlets and sources inject, junctions sum, and splitters divide, and the advected scalars are then blended mass-weighted by that flow.
Because conserved scalars mix linearly, each edge receives its adiabatic-mixing state, from which the closure recovers the temperature.

Two kinds of network spread $h_t$ far enough to need this.
A reacting network carries absolute, formation-inclusive enthalpies, so an unburnt air edge and a burnt edge lie at very different $h_t$.
A network carrying a heat-release flame does the same for a different reason.
The flame raises the total enthalpy of its outflow by $\Delta h_t = \dot{Q}/|\overline{\dot m}|$, where $\dot{Q}$ is the prescribed power, so the edges downstream of it lie hundreds of kelvin above the feed.
Using the mass flow it has already propagated, the seed adds this rise on top of the mixing estimate.

That divisor is exact wherever an inlet prescribes the flow, and an estimate wherever it does not, since a total-pressure inlet leaves its mass flow to the solve and the propagation falls back to $\dot m_{\text{ref}}$.
Which direction the estimate errs in matters, because the enthalpy rise varies as $1/\overline{\dot m}$ and the energy row's sensitivity to the mass flow steepens without bound as the flow falls.
A reference measured below the true flow overstates the rise and seeds the flame hot, which the solve absorbs in a few extra steps.
Set well above it, the reference instead seeds the flame cold, on the steep side, where the first step drives the mass flow smaller still until the line search rejects every trial and the iteration stalls.
Each solve therefore compares the flow its flame seed assumed against the one it reached, and reports a flame seeded from a mass flow an order of magnitude too large (tests: `test_cold_flame_seed_is_reported`, `test_heat_release_flame_converges_from_default_seed`, `test_pt_inlet_flame_converges_from_default_seed`).
Leaving $\dot m_{\text{ref}}$ unset is the reliable choice, since it is then derived from the boundary specification, where the error stays in the direction the solve absorbs.

## How much flow the seed carries {#sec-solver-seed-scale}

The seed's enthalpy decides which region the iteration starts in; its mass flow decides whether the first steps stay there.
Every seeded edge carries a fixed fraction of a flow scale, and $\dot m_{\text{ref}}$ is estimated from the boundary pressure drop across an edge of median area.
That estimate takes no account of a restriction.
Where the flow is set by an orifice, a valve or a nozzle throat rather than by friction, it therefore exceeds what the network passes.
The excess reaches one to two orders of magnitude when the restrictions are severe, and the iteration then begins beyond any state the network can hold.

A second estimate closes that gap, built from the areas instead of from the pressure drop.
Each edge passes at most its own area times the critical mass flux of the boundary state feeding it.
The network in turn passes at most the smallest total capacity of any set of edges whose removal separates the feeds from the outlets.
That smallest cut equals the largest flow the capacities admit [@ford_fulkerson_1956], which is what makes it computable.
The distinction from the tightest single edge is what makes it usable: a narrow bleed line limits a passage in series, and does not limit a network that can route around it.
The seed takes the smaller of the two estimates, and never less than three tenths of the compiled reference, since a friction-limited network has no throat and its areas bound nothing.

Two kinds of network keep the compiled reference regardless.
A heat-release flame divides its power by the seeded flow, so a smaller flow means a larger seeded rise, which is the difficulty of the previous section in reverse.
A reacting network is seeded through the graph for the same reason.
The estimate is also left alone where the subsonic check is off, since a caller asking for the branch a cold seed reaches should get exactly that (tests: `tests/test_solver_seeding.py`).

## Damped Newton steps {#sec-solver-damping}

Each iteration solves the scaled Newton system, damped in the Levenberg–Marquardt manner so that a step remains well defined even where the Jacobian is momentarily singular, given as:

$$
\big(\overline{\mathbf{J}}^{\top}\overline{\mathbf{J}} + \lambda\mathbf{I}\big)\,\delta\mathbf{y} = -\,\overline{\mathbf{J}}^{\top}\widehat{\mathbf{R}},
$$

where $\overline{\mathbf{J}}$ is the scaled Jacobian, $\widehat{\mathbf{R}}$ the scaled residual, $\delta\mathbf{y}$ the update, and $\lambda$ the damping parameter.
For $\lambda \to 0$ the step is the pure Newton step, which recovers quadratic convergence near the solution.
For larger $\lambda$ it blends toward a small gradient-descent step, making progress where the pure step would overshoot, or where the Jacobian has lost rank.
One such place is the undetermined split of a perfectly symmetric branching network at rest (see [well-posedness](well-posedness.md#sec-wellposed-physical-indeterminacy)).
The solver adapts the damping per iteration, raising it when a step fails to reduce the residual and lowering it as the iteration nears the solution.
Robustness far from the solution and speed near it are thereby traded automatically.

Descent alone does not bound where the iteration may go, because descent itself can lead into one unphysical region.
Spending an edge's total enthalpy on kinetic energy drives its static enthalpy $h = h_t - u^2/2$ toward zero, which is the vacuum limit.
From certain starts the scaled residual norm falls monotonically the whole way there, so every step along that path is a genuine descent step.
Neither a shorter step nor a heavier damping prevents the descent.
The solver therefore refuses the region rather than the step: a state holding less than a thousandth of its total enthalpy as static, about Mach $71$, is given an infinite merit.
The line search then shortens the step instead of accepting it.
That bound lies far outside the modeled scope by construction.
No converging solve across the shipped example models and the robustness battery takes an iterate below eight hundredths, so the bound lies roughly a factor of eighty from any state that reaches an answer.
Refusing the region leaves every converged state and iteration count of that set unchanged (test: `test_the_merit_refuses_a_state_at_the_vacuum_limit`).

## The continuation {#sec-solver-continuation}

One structural difficulty remains beyond the reach of the damped Newton step.
A pressure loss is quadratic in the flow, so its flow derivative vanishes at rest and the rows belonging to passages at zero flow lose their sensitivity to the very unknown they determine (see [well-posedness](well-posedness.md#sec-wellposed-zero-flow)).
Hydraulic pipe-network solvers meet the same singularity, since their loss law is likewise quadratic.
The Jacobian of the global gradient algorithm [@todini_pilati_1988] degenerates at rest, and @elhay_simpson_2011 prove it singular whenever the zero-flow pipes form a loop, or a path between fixed-head nodes, introducing a linear surrogate as the cure.
The solver answers it by continuation [@allgower_georg_1990], solving a sequence of regularized problems in which each is warm-started from the last and the sequence ends at the exact equations.

Two terms in the discrete equations can restore the rank the quadratic coupling loses, and they act independently.
The artificial resistance is one, being linear in the flow, and it holds the smallest singular value of the Jacobian at a floor set by $\kappa$.
The smoothing width is the other.
It is present in any case, since the loss law is regularized as $\dot m\,\sqrt{\dot m^2 + \varepsilon^2}$ so that the residual stays complex-analytic (see [derivatives and smooth switches](derivatives.qmd#sec-smooth-switches)), and the flow derivative of that form at rest is $\varepsilon$ rather than zero.
Measured on a two-branch loop at exactly zero flow, the smallest singular value falls in proportion to $\varepsilon$ with $\kappa = 0$, and saturates at the $\kappa$ floor once the artificial resistance is present.

Because the width is there regardless, it is the one the schedule drives.
The stages are widths, given as:

$$
\varepsilon / \dot m_{\text{ref}} \in \{3\times10^{-2},\ 3\times10^{-3},\ 10^{-4},\ 10^{-6},\ 10^{-8}\},\qquad \kappa = 0,
$$

each stage warm-started from the previous solution, and a stage that fails is skipped rather than fatal, so the state and the width of the finest stage that did converge are the ones returned.
The opening width is what lets a branch reverse: a manifold whose high-pressure outlet feeds back into its junction does not find that direction from a start at $10^{-4}$, and does from $3\times10^{-2}$ (test: `test_a_branch_that_reverses_needs_the_wide_opening_rung`).
The stages below $10^{-4}$ remove what the width leaves in the answer.
That imprint is second order in $\varepsilon$, as $\sqrt{\dot m^2+\varepsilon^2} = |\dot m| + \varepsilon^2/2|\dot m| + O(\varepsilon^4)$ implies, and it reaches zero in double precision by $\varepsilon = 10^{-6}\dot m_{\text{ref}}$.
Those stages cost one iteration or none, since a state converged at one width already satisfies the sharper equations to tolerance.
On the Greyvenstein–Laurie network the imprint falls as $6.8\times10^{-4} \to 7.6\times10^{-7} \to 0$ across the last three stages.

The artificial resistance therefore has no place in the default schedule, and none of its stages carries one.
It is kept for the longer schedule a failed solve is retried with, where opening it wide is one of the starts worth trying.
The quiescent start does not depend on it: a two-branch loop between fixed pressures, which is the configuration @elhay_simpson_2011 prove singular, converges from exactly zero flow at $\kappa = 0$ and $\varepsilon = 10^{-12}\dot m_{\text{ref}}$ in eight iterations (tests: `test_quiescent_cold_start_converges`, `test_long_serial_chain_cold_start`, `test_many_parallel_branches_converge`).

Here the treatment departs from the hydraulic-network practice it otherwise shares.
There the linear surrogate is applied locally and kept permanently, which perturbs the solution the solver converges to, and @gorev_2022 report that the treatment in present use can converge to distinctly inaccurate results on networks containing low-resistance pipes.
Sharpening the width to zero instead leaves no trace of the regularization in the converged state, and the schedule sharpens it until the answer stops moving.

## When the start is the difficulty {#sec-solver-restart}

Not every failure is a property of the network.
A state carrying flows too large for the line search to correct stalls the iteration on a network that solves readily from rest.
Three kinds of start arrive that way: one restored from a case saved at a distant operating point, one written out by a user, and one produced by an earlier sweep that has since moved.
A failed solve is therefore retried, from three starts that address three different reasons for failing.

The caller's own state comes first, with its flow directions kept and its magnitudes dropped to the seed scale.
The directions are the informative part of a guess and the magnitudes are what stalls the iteration.
Then a near-stagnation seed, which reaches the subsonic branch where the demand is over-critical.
Then a longer continuation, which opens the artificial resistance an order of magnitude wider and closes it in smaller steps.
That last handles a distribution manifold on which the short schedule fails, and is tried only where the caller chose no schedule of their own.

Each retry runs only after a failure, so none of them can reach a state that has already converged.
On a network that fails anyway they cost up to four attempts before the same failure is reported.
That has been measured at eight times the iterations of the single attempt on an over-critical orifice, which is the cost of the cases they recover.
A solve names the retry that worked, so a state reached by a recovery is always distinguishable from one the seed reached directly (tests: `tests/test_solver_seeding.py`).

## Reuse between and within solves {#sec-solver-reuse}

Several kinds of reuse keep repeated solves inexpensive.
Each continuation stage begins from the converged state of the previous stage, so the friction is removed by a sequence of easy corrections rather than one hard solve.
Within a reacting recovery, each edge caches its last converged composition, temperature, and density per closure leg.
Seeded from that record, the equilibrium iteration and the density root converge in a step or two rather than from a cold guess.
The cache is allocated fresh for each pass, so nothing carries between iterates, and a warm start only supplies an initial iterate and never enters a residual.
It therefore changes the *cost* of a solve but not its *result*, which a test checks directly.
The density seed carries one extra condition: its bracket is widened around the cached value only within a bounded neighbourhood, and beyond that the quiescent bracket is used instead.
That bracket opens below every root and rises, so it reliably selects the physical branch, whereas a distant seed could enclose the dense supersonic root at high flux (see [the subsonic backstop](#sec-solver-subsonic)).

## The subsonic backstop {#sec-solver-subsonic}

Beside the physical subsonic root, the steady equations admit a spurious supersonic one at over-critical operating points, and a cold seed can reach it.
The present scope is subsonic (see [scope and limitations](limitations.md#sec-limits-mean-flow)), so the solver checks a converged solve for a supersonic edge before returning it.
When it finds one, it re-solves once from a near-stagnation seed, which reliably reaches the subsonic branch when one exists, and keeps that recovery only if it lowers the peak Mach number.
What remains after the recovery is then judged in two bands.
A flow marginally past a sonic throat, an over-driven orifice that chokes and lies just supersonic on the isentropic relation, is kept with a warning as a near-choke state at the edge of the scope.
A flow running *far* past the speed of sound is instead the spurious or ill-posed branch, which indicates an over-critical demand or a resistance-free loop (see [the modeling guide](../reference/modeling-guide.md)).
Such a solve is returned marked not converged, so a strongly supersonic result is never returned as an accepted solution.
The check is on by default, and `nefes.config.enforce_subsonic = False`, or the same argument per solve, accepts the raw branch regardless of Mach number.
Genuine choking is untouched, since a real throat pins at Mach one and stays below the supersonic threshold (tests: `tests/test_subsonic_scope.py`).

With the mean-flow operating point found, the acoustic operator is assembled about it and the analyses of [the perturbation network](perturbation-network.md) proceed.
