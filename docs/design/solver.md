# The solver

Newton's method converges rapidly near a solution and often not at all far from one, so iterating it alone on the network equations would fail when the solver must start from rest with no prior guess.
This document describes the safeguards that close that gap: scaling, step damping, and staged continuation that together find the operating point from rest on an arbitrary network, and the reuse of previous solutions that keeps later solves inexpensive.
It relies on the exact Jacobian from [the complex-step derivative](complex-step.qmd) and the assembled equations of [assembly](assembly.md), and it puts into practice the *discovery over prescription* principle of [the design philosophy](philosophy.md).

## Nondimensionalization {#sec-solver-scaling}

The network variables span many orders of magnitude — a mass flow of order unity beside a total enthalpy of order $10^5$ — so an unscaled residual makes a convergence tolerance meaningless and the linear algebra needlessly ill-conditioned.
The solver therefore works in nondimensional variables and residuals, scaling each unknown by a reference quantity and each residual by the reference of its own kind, given as:

$$
\widehat{\dot m} = \frac{\dot m}{\dot m_{\text{ref}}},
\quad
\widehat{p} = \frac{p}{p_{\text{ref}}},
\quad
\widehat{h}_t = \frac{h_t}{c_p T_{\text{ref}}},
$$

where the hatted quantities are the scaled unknowns and $\dot m_{\text{ref}}$, $p_{\text{ref}}$, $T_{\text{ref}}$ are the problem references.
With mass, pressure, and energy residuals each reduced to order unity, "small" means the same thing across every equation, and the convergence test and the linear solve both behave.
The references are partly set by the user and partly estimated automatically.
The network carries $p_{\text{ref}}$ and $T_{\text{ref}}$, defaulting to $101325\,\mathrm{Pa}$ and $300\,\mathrm{K}$ (see [reference/parameters](../reference/parameters.md)).
Unless overridden, $\dot m_{\text{ref}}$ and $h_{\text{ref}}$ are derived at build time from the boundary specification, as the total specified inflow, an isentropic estimate from the largest boundary pressure drop, or a low-Mach fallback for a quiescent network.
For a perfect gas $h_{\text{ref}} = c_p T_{\text{ref}}$.
During the solve the mass and enthalpy scales are re-measured from the realized inlet flows at each continuation ($\kappa$) stage, while $p_{\text{ref}}$ stays fixed.
The scaling therefore follows the flow once it establishes, without collapsing at the quiescent start.

## The feed-mixing seed {#sec-solver-seed}

Newton converges from a guess lying within the region of attraction of the root.
The one quantity that can place a guess far outside it is the total enthalpy, which the network spreads across its edges while the pressure and the mass flow stay comparatively uniform.
A single uniform enthalpy is therefore an adequate start only when every edge sits near the same $h_t$; where it does not, the solver seeds each edge by propagating the feeds through the graph.
The mass flows are propagated first (inlets and sources inject, junctions sum, splitters divide), and the advected scalars, $h_t$ and the mixture fractions, are then blended mass-weighted by that flow.
Because conserved scalars mix linearly, each edge lands at its adiabatic-mixing state, from which the closure recovers the temperature.

Two kinds of network spread $h_t$ far enough to need this.
A reacting network carries absolute, formation-inclusive enthalpies, so an unburnt air edge and a burnt edge sit at very different $h_t$.
A network carrying a heat-release flame does the same for a different reason: the flame raises the total enthalpy of its outflow by

$$
\Delta h_t = \frac{\dot{Q}}{|\overline{\dot m}|},
$$

where $\dot{Q}$ is the prescribed power, so the edges downstream of it sit hundreds of kelvin above the feed.
The seed adds this rise on top of the mixing estimate, using the mass flow it has already propagated.

That divisor is exact wherever an inlet prescribes the flow, and an estimate wherever it does not.
A network fed through a total-pressure inlet leaves its mass flow to the solve, so the propagation has nothing to carry onto the flame's edge and falls back to $\dot m_{\text{ref}}$.
On its own the estimate errs in a forgiving direction.
Measured cold, it does not account for heat release throttling the flow, so it sits *below* the true value, which overstates the rise and seeds the flame hot.
An error in that direction is inexpensive: the solve absorbs it, taking more steps as the discrepancy grows.
The expensive direction is a reference set well *above* the true flow, which understates the rise and seeds the flame cold, on the steep side described below.
A solve therefore compares the flow its flame seed assumed against the one it reached, and reports a flame seeded from a mass flow an order of magnitude too large, naming $\dot m_{\text{ref}}$ as the quantity to reconsider (tests: `test_cold_flame_seed_is_reported`, `test_pt_inlet_flame_converges_from_default_seed`).
Leaving $\dot m_{\text{ref}}$ unset is the reliable choice: it is then derived from the boundary specification, where the error stays in the forgiving direction.

Seeding the burnt side cold is not a matter of a few wasted iterations.
The enthalpy rise varies as $1/\overline{\dot m}$, so the energy row's sensitivity to the mass flow, $\partial(\Delta h_t)/\partial\overline{\dot m} = -\dot{Q}/\overline{\dot m}^{2}$, steepens without bound as the flow falls.
A guess on the cold side of that wall sends the first step toward a smaller mass flow, which steepens the wall further; the line search then rejects every trial and the iteration stalls with the flow collapsed toward rest.
Anticipating the rise in the seed starts the iteration on the shallow side, and the solve converges in a handful of steps at any heat release (tests: `test_heat_release_flame_converges_from_default_seed`, `test_heat_release_flame_default_seed_matches_ramped_solve`).

## Damped Newton steps {#sec-solver-damping}

Each iteration solves the scaled Newton system, damped in the Levenberg–Marquardt manner so that a step remains well defined even where the Jacobian is momentarily singular, given as:

$$
\big(\overline{\mathbf{J}}^{\top}\overline{\mathbf{J}} + \lambda\mathbf{I}\big)\,\delta\mathbf{y} = -\,\overline{\mathbf{J}}^{\top}\widehat{\mathbf{R}},
$$

where $\overline{\mathbf{J}}$ is the scaled Jacobian, $\widehat{\mathbf{R}}$ the scaled residual, $\delta\mathbf{y}$ the update, and $\lambda$ the damping parameter.
For $\lambda \to 0$ the step is the pure Newton step, which recovers quadratic convergence near the solution.
For larger $\lambda$ it blends toward a cautious gradient-descent step, making progress where the pure step would overshoot, or where the Jacobian has lost rank.
One such place is the undetermined split of a perfectly symmetric branching network at rest (see [well-posedness](../theory/well-posedness.md#sec-wellposed-physical-indeterminacy)).
The damping is adapted per iteration, raised when a step fails to reduce the residual and lowered as the iteration homes in, so the solver interpolates automatically between robustness far out and speed near the answer.

## The artificial-resistance continuation {#sec-solver-continuation}

One structural difficulty remains beyond the reach of the damped Newton step.
In a network driven only by pressure boundary conditions, the residuals have zero first-order sensitivity to the flows at the quiescent state, so no step can start the flow moving (see [well-posedness](../theory/well-posedness.md#sec-wellposed-zero-flow)).
The cure is a continuation in a physical parameter [@allgower_georg_1990]: a small fictitious friction $\kappa$ added to every pressure-type row.
This injects first-order flow sensitivity without changing the final answer.
With the friction active the network behaves like a resistive circuit, in which pressure differences push directly on the flows, and the solver locates the flow pattern readily.
Hydraulic pipe-network solvers meet the same zero-flow singularity, since their loss law is likewise quadratic in the flow.
The Jacobian of the global gradient algorithm [@todini_pilati_1988] degenerates at rest, and @elhay_simpson_2011 prove it singular whenever the zero-flow pipes form a loop, or a path between fixed-head nodes, introducing the same linear-surrogate cure.
Of course, upon convergence, the artifical resistance should vanish.
Therefore, it is applied through a sequence of stages, given as:

$$
\kappa \in \{0.1,\ 0.01,\ 0\},
$$

each stage warm-started from the previous solution, with a smoothing width $\varepsilon = \max(0.3\kappa,\ 10^{-4})\,\dot m_{\text{ref}}$ that rounds the transport upwind switches and the other regularized primitives (see [transport](../theory/transport.qmd) and [the smoothness contract](smoothness-contract.md#sec-smooth-primitives)).
At $\kappa = 0.1$, $0.01$, and $0$ this gives $\varepsilon = 0.03$, $0.001$, and $10^{-4}$ times $\dot m_{\text{ref}}$ respectively, sharpening toward the exact, friction-free equations on the final stage.
This is a continuation in a physical parameter rather than a numerical device.
Every intermediate problem is a well-posed resistive network, and only the limit $\kappa \to 0$ restores the original equations, reached along a path that stays nonsingular throughout (tests: `test_quiescent_cold_start_converges`, `test_long_serial_chain_cold_start`, `test_many_parallel_branches_converge`).
Here the treatment also parts from the hydraulic-network practice it otherwise shares.
There the linear surrogate is applied locally and kept permanently, which perturbs the solution the solver converges to, and @gorev_2022 report that the treatment in present use can converge to distinctly inaccurate results on networks containing low-resistance pipes.
Driving $\kappa$ to zero instead leaves no trace of the regularization in the converged state.

## Warm-start caches {#sec-solver-warmstart}

Several kinds of reuse keep repeated solves cheap.
Within a solve, each continuation stage begins from the converged state of the previous stage, so the friction is removed by a sequence of easy corrections rather than a single hard solve.
Across the reacting recovery, each edge carries a small cache of its last converged composition and temperature, together with the density its kinetic-energy root settled at.
There is one such density per closure leg, since a marker-gated edge solves the frozen and the burnt leg separately, and the two settle at very different densities.
The equilibrium iteration seeds from the first pair, and the outer density root opens its bracket around the second instead of at the quiescent density; both then converge in a step or two rather than from a cold guess.
The saving grows with the size of the product slate, because a cold equilibrium needs more Newton steps the more species it carries while a warm one still needs about one.

The cache is allocated fresh for each residual, Jacobian or state-table pass, so nothing carries between iterates and every pass remains a pure function of the state handed to it.
The reuse is entirely *within* a pass: one edge's recovery evaluates its closure repeatedly inside the kinetic-energy root, and each of those evaluations seeds from the one before.

Because a warm start only supplies an initial iterate and never enters a residual, it changes the *cost* of a solve but not its *result*.
A test checks that invariance directly, so the caches can never silently perturb the answer.
The density seed carries one extra condition.
Its bracket is widened around the cached value only within a bounded neighbourhood.
Beyond that the quiescent bracket is used instead, since it opens below every root and rises, and so reliably selects the physical branch.
A distant seed could otherwise enclose the dense supersonic root at high flux (see [the subsonic-scope check](#sec-solver-subsonic)).

A converged solution recovers its edge-state table once and keeps it, so reading fields off a result does not re-run the network's chemistry per access.

## The subsonic-scope backstop {#sec-solver-subsonic}

Beside the physical subsonic root, the steady equations admit a spurious supersonic one at over-critical operating points, and a cold seed can land on it.
The present scope is subsonic (see [scope and limitations](../theory/limitations.md#sec-limits-mean-flow)), so a converged solve carrying a supersonic edge is checked before it is returned.
When it does, the solver re-solves once from a near-stagnation seed, which reliably reaches the subsonic branch when one exists, and keeps that recovery only if it lowers the peak Mach number.
What remains after the recovery is then judged in two bands.
A flow a hair past a sonic throat, an over-driven orifice that chokes and sits just supersonic on the isentropic relation, is kept with a warning as a near-choke state at the edge of the scope.
A flow running *far* past the speed of sound is instead the spurious or ill-posed branch, which indicates an over-critical demand or a resistance-free loop (see [the modeling guide](../reference/modeling-guide.md)).
Such a solve is returned marked not converged, so a strongly supersonic result is never handed back as an accepted solution.
The check is on by default, and `nefes.config.enforce_subsonic = False`, or the same argument per solve, accepts the raw branch regardless of Mach number.
Genuine choking is untouched, since a real throat pins at Mach one and stays below the supersonic threshold (tests: `tests/test_subsonic_scope.py`).

With the mean-flow operating point found robustly, the acoustic operator is assembled about it and the analyses proceed; the practices that keep the result reproducible across environments are collected in [reproducibility](reproducibility.md).
