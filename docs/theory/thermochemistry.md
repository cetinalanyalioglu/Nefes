# Thermochemistry and reacting flow

The mean-flow framework is deliberately independent of the gas model: the element residuals and the choking rows read only the *recovered state* an edge carries, never the thermodynamic closure that produced it (see [state and recovery](state-and-recovery.qmd)).
This document describes the reacting closure that meets the same gas-model boundary as the perfect gas, namely a variable-composition, chemically reacting mixture.
It then shows how combustion, heat release, and the attendant temperature rise follow from what is already built, with no new element for the reaction itself.

Two design decisions carry the whole construction, and both are chosen so that reaction changes the *equation of state* rather than the *balances*.
The first is to transport conserved mixture fractions and constrain the species to chemical equilibrium, so that composition is carried by the same donor–upwind relations as any other scalar.
The second is to carry *absolute* total enthalpy, including the enthalpy of formation, so that an adiabatic reaction conserves the transported energy and needs no source term.

## The gas-model boundary and its two parts {#sec-thermo-closure-interface}

State recovery is a map from an edge's carried variables to the full thermodynamic and kinematic state the residuals read.
Its structure is identical for every closure (see [state and recovery](state-and-recovery.qmd#sec-state-recovery-closure)).
For a reacting gas that map takes the carried variables $(\dot m,\ p,\ h_t)$ *together with* the edge's transported composition and area, and returns the density, temperature, sound speed, and derived stagnation state.
The solver reaches thermochemistry *only* through that boundary.
Neither the element rows nor the choking complementarity names a concrete gas model, so the perfect gas and the reacting mixture are interchangeable behind it.

Concretely the work divides between two parts, and keeping the division sharp is what lets each be tested on its own.
Thermochemistry proper carries the species data, as NASA-style polynomials [@mcbride_2002], together with the chemical-equilibrium solve.
It is entirely independent of the network: its inputs and outputs are purely thermodynamic, being composition, enthalpy, pressure, and derived properties, with no notion of an edge or an element.
On the network side sits a thin layer that forms the thermodynamic point from an edge's carried variables, calls that engine, and writes the result into the edge-state table the assembly reads.
The equilibrium solve uses an element-potential (CEA-style) Gibbs minimization [@gordon_mcbride_1994], formulated to be branch-free so that the complex-step derivative propagates through it natively (see [derivatives](derivatives.qmd#sec-cs-analyticity)).
Each Newton step of that minimization forms and solves a reduced system whose size is set by the number of chemical *elements* rather than the number of species — four to ten rows for the mixtures of practical interest.
Two properties of that system are used when it is built and solved.
Its element-element block is symmetric, and its border columns are the total-mole and energy rows transposed, so the kernel forms only half of the block and one copy of the border.
At that size a dense factorization written for the purpose is faster than a call into a library solver, so the kernel factors the system directly.
Where a matrix carries more than one right-hand side, as the sound-speed sensitivity does, the single factorization serves them all.
The factorization pivots on the real part of a candidate rather than its magnitude, which keeps the pivot sequence independent of any imaginary seed and so leaves the complex step through it exact.

## Absolute enthalpy and the source-free energy balance {#sec-thermo-absolute-enthalpy}

The reacting closure shifts the energy datum from the sensible enthalpy of the perfect-gas model to the *absolute* enthalpy, and this single choice is what removes the reaction source from the energy equation.
The transported quantity becomes the absolute total enthalpy, given as:

$$
h_t \;=\; h_{\text{abs}}(\mathbf{Y}_{\text{el}}, T) + \tfrac{1}{2}u^2,
$$

where $h_{\text{abs}}$ is the absolute specific enthalpy of the mixture — including the enthalpy of formation of its constituents — evaluated at the local composition and temperature, and $\tfrac{1}{2}u^2$ is the specific kinetic energy.
Because a constant-pressure adiabatic reaction conserves the absolute enthalpy exactly, the mixing and reaction of streams impose *no* source on the transported energy.
The chemical energy released by recombination is already accounted for in the datum.
Its temperature rise appears not as an added term but as the equilibrium temperature $T_{\text{eq}}(\mathbf{Y}_{\text{el}}, h, p)$ evaluated at the conserved enthalpy.
Intuitively, the flame does not *add* energy to the balance; it *redistributes* enthalpy from chemical to thermal form at fixed total, and the equation of state reports the resulting temperature.
This is why the enthalpy transport of [transport](transport.qmd) needs no reaction term: the chemistry belongs to the closure, not to the balance, so the per-edge transport equation is untouched.

## Transported mixture fractions {#sec-thermo-mixture-fractions}

Composition may run to hundreds of species, yet the quantity that is genuinely *conserved and convected* is low-dimensional.
Chemical equilibrium fixes the species once the **elemental make-up** and the thermodynamic state are known.
The framework therefore transports conserved mixture fractions and reconstructs the species from equilibrium, rather than transporting the species themselves.
Two descriptors are provided behind one composition abstraction:

- elemental mass fractions for the general case of several streams or fuels, at roughly four to five scalars;
- a single mixture fraction for the two-stream special case, at one scalar.

The dimensionality therefore scales with the number of *elements*, not with the number of species.

The transported mixture fractions are expanded to an elemental composition before any species-set call, given as:

$$
\mathbf{Y}_{\text{el}} \;=\; \sum_{i=1}^{K} Z_i\,\mathbf{Y}_{\text{el}}^{(i)},
$$

where $Z_i$ is the transported mixture fraction of feed stream $i$, $\mathbf{Y}_{\text{el}}^{(i)}$ is that feed stream's fixed elemental composition, and $K$ is the number of feed streams.
The expansion is linear, so the species set only ever receives an elemental or species composition, never a network-specific mixture fraction.
Keeping the species set independent of the network is exactly what that separation gives.
The donor mixes of [transport](transport.qmd#sec-transport-donor-enthalpy) are convex combinations, so the transported fractions stay realizable at convergence, non-negative and summing to one, without any clipping.
Each mixture fraction adds exactly one unknown and one transport row per edge, which preserves the square $(3 + N_s)E$ system of [equation structure](equation-structure.md#sec-eqstruct-transported-scalars).
Combustion then requires no special element: it occurs wherever streams of differing mixture fraction meet and mix at a junction, and the equilibrium closure reports the burnt state there (tests: `test_passive_tracer_mixes_mass_weighted`, `test_problem_has_extra_scalar`, `test_branched_mixing_converges_from_seed`).

### Auto-discovered and declared streams

Which streams the network transports is set in one of two modes.
By default (**auto**) the streams *are* the distinct injected compositions of the inlets, mass sources, and backflow-bearing outlets.
They are merged automatically, so injecting the same composition in several places costs a single scalar.
A feed then names a species mixture, and the build discovers the stream set.
Alternatively the streams may be **declared** up front, `equilibrium(streams={...}, mode="declared")`, which fixes a named, closed basis; each feed then states its composition as a blend over those streams (`composition={stream_label: amount}`) rather than a raw species mixture.

The declared mode decouples *which composition degrees of freedom exist* from *how many feeds there are*.
A single **premixed** inlet, given as a blend of two declared streams (a fuel and an oxidizer), keeps those streams separate.
Its mixture fraction, the equivalence ratio, is therefore a live degree of freedom that can fluctuate, even though there is one inlet and no in-line injector.
In auto mode the same premix would collapse to a single stream pinned to $Z = 1$, carrying no composition degree of freedom; declaring the two streams is what makes the equivalence ratio drivable.
The mean species composition is identical either way: keeping the streams separate is bookkeeping that changes only the transported degrees of freedom, not the physics (tests: `test_species_equal_the_single_composition_premix`, `test_premixed_inlet_carries_two_live_streams`).

### The product species set

The streams fix the transported *elements*; a separate choice fixes the *species* the equilibrium closure resolves those elements into — the product species set.
By default the species set is derived automatically, and the user names no species at all.
The feed compositions fix the reachable elements, and the candidate product slate is every gas-phase species the packaged NASA Glenn / CEA data can build from those elements.
That slate is broad, since a hydrocarbon–air pool admits on the order of a hundred species, while only a few tens are non-trace at equilibrium.
When the candidate count is large, the build therefore reduces the slate to the species carrying a non-negligible mole fraction across the lean-to-rich feed-mixing range, sampled at temperatures bracketing the burnt-gas state.
The reduction is a modelling economy, not a physical assumption: the discarded species are those whose equilibrium abundance is negligible over the operating envelope the feeds span.
Five settings on `equilibrium()` adjust how far it goes:

- `reducer`, the reducer itself, with `"none"` keeping every candidate;
- `reduce_threshold`, the trace mole-fraction cutoff below which a species is dropped;
- `reduce_above`, the candidate count above which the reduction runs at all;
- `max_species`, a ceiling on the kept count;
- `must_species`, species to keep regardless of abundance.

Left at their defaults these give a slate that is physically sufficient for a typical hydrocarbon–air flame.
Tightening the cutoff or lowering the gate trims it further, whereas disabling the reducer keeps the full candidate set.
The cutoff and the ceiling measure importance differently, and the difference matters when the question is *how large a set a case needs*.
A cutoff ranks a species by its own peak mole fraction against a fixed threshold, whereas the ceiling ranks all candidates against each other and keeps the highest few.
Sweeping `max_species` upward, with the cutoff loosened so it does not bind first, answers that question directly, where sweeping the cutoff answers it only indirectly.
The ceiling is a ceiling, not a target: it discards the lowest-ranked non-trace species, but it never fills the slate up to the ceiling with trace ones.
Two kinds of species always survive it, and both count against its limit: the `must_species`, and one carrier of every fed-in element.
Hence the element-potential solve never lacks a constituent it must balance.
The mole fractions that the cutoff and the ranking read are always those of the *full* candidate equilibrium, never those of a truncated set.
Once a set is truncated the surviving species re-equilibrate, so at an aggressive ceiling the kept set may not reproduce the full-slate state.
That is exactly the effect a size sweep is meant to reveal, and the reduction warns when a ceiling discards species that clear the cutoff.

The derivation is deferred to the moment the network is built, because it needs the feeds, which are a property of the assembled network rather than of the gas model.
An explicit species set overrides this: passing `equilibrium(species_set=...)` fixes the species set and disables the automatic rewrite.
Its argument may be a subset of the packaged data, a custom `thermo.inp`, or a Cantera-subset mechanism.
Because the automatic reduction policy can evolve, the explicit form is the one to use when a fixed, reproducible species set matters; the automatic form is the default for a concise model whose slate need only be physically sufficient.
Either way the resolved species set is inspectable once the network is built, through `net.gas.species_names` and the `reduction_report` recording which candidates were kept.
The same policy resolves the slate whether a case is loaded from file or a network is built in Python, so the two paths never diverge (tests: `test_deferred_library_reproduces_an_explicit_slate`, `test_python_build_matches_the_shared_policy`).

## The equilibrium equation of state and its kinetic-energy coupling {#sec-thermo-equilibrium-eos}

With the elemental composition in hand, the equation of state is the chemical-equilibrium solve, which returns the thermodynamic state from the conserved variables, given as the map:

$$
(\mathbf{Y}_{\text{el}},\ h,\ p) \;\longmapsto\; (T,\ \varrho,\ c_{\text{eq}},\ W),
$$

where $h$ is the static enthalpy, $T$ the equilibrium temperature, $\varrho$ the density, $c_{\text{eq}}$ the *equilibrium* sound speed, and $W$ the mixture molar mass.
The species set distinguishes the equilibrium sound speed from the frozen one, and the choking treatment of [choking](choking.qmd) uses the equilibrium value.
For a reacting stream the sonic condition is set by the sound speed at which composition re-equilibrates.
Recovery has the same structure as in the perfect-gas case, a scalar root enforcing kinematic and thermodynamic consistency, with only the equation of state replaced.

The reacting recovery carries the kinematic coupling exactly, which is what makes it valid at finite Mach number rather than only in the low-speed limit.
The static enthalpy left to the gas depends on the density through the velocity, and the consistency condition is a bracketed root on the static enthalpy, given as:

$$
h \;=\; h_t - \tfrac{1}{2}u^2 = h_t - \frac{m^2}{2\varrho^2},
\qquad
\varrho = \varrho_{\text{eq}}(\mathbf{Y}_{\text{el}}, h, p),
$$

where $m = \dot m/A$ is the mass flux density and $\varrho_{\text{eq}}$ is the equilibrium density at the given composition, static enthalpy, and pressure.
Solving this outer root returns the *exact* static state rather than the $\mathcal{O}(M^2)$ approximation $h \approx h_t$.
Its derivatives are spliced by the implicit function theorem in exactly the manner of the perfect-gas recovery, so the complex-step Jacobian remains exact (tests: `test_ke_burnt_static_matches_oracle`, `test_ke_complex_step_matches_fd_warm_cache`, `test_ke_frozen_leg_self_consistent`).

Every evaluation of the residual above is a full equilibrium solve.
The cost of the recovery is therefore set by how many the root takes, and that in turn by where its bracket starts.
Opened at the quiescent density, it takes of order ten iterations.
Opened around the density the same leg converged to a moment earlier, it takes one or two; that earlier density is the next Newton iterate, or a complex-step column whose real part has not moved (see [the solver's reuse](solver.md#sec-solver-reuse)).
The residual is strictly increasing on the subsonic branch, so the root is unique there and the seed changes only the path to it, never the answer (test: `test_kinetic_energy_root_is_invariant_to_the_density_seed`).

## Condensed-phase products {#sec-thermo-condensed-phase}

Rich combustion carries the equilibrium beyond the gas phase.
When the carbon-to-oxygen ratio of the burnt mixture exceeds unity, there is not enough oxygen to bind every carbon atom as carbon monoxide, so the excess carbon condenses as solid soot.
A purely gaseous species set cannot represent that state, and the element-potential system for it is singular.
The equilibrium solve therefore admits condensed species as an integral part of the same minimization.
A condensed species enters as a **pure phase at unit activity**, so its chemical potential is its standard Gibbs energy alone, with no mole-fraction or pressure term:

$$
\frac{\mu_c}{R T} \;=\; \frac{g_c(T)}{R T},
$$

where $g_c$ is the standard molar Gibbs energy of the condensed species and the absence of a $\ln(n_c/n)$ term is what distinguishes a pure phase from a gaseous one.
Its mole number is a direct unknown of the reduced Newton system, appended as one row and column carrying the element couplings $a_{ic}$.
In the enthalpy-constrained solve that row also carries the enthalpy coupling which ties it to the temperature correction.
A condensed phase therefore adds to the element balance and to the energy balance, without ever entering the gas total-mole constraint.

Which condensed phases are present is itself part of the solution, decided on the real state so the complex-step derivative is untouched.
A phase is admitted when forming it would lower the Gibbs energy, given as the condition that its potential undercuts the element-potential combination:

$$
\frac{g_c}{R T} \;<\; \sum_{i} a_{ic}\,\pi_i,
$$

where $\pi_i$ is the potential of element $i$ and $a_{ic}$ the number of atoms of element $i$ in the condensed species; a phase whose mole number is driven to zero during the iteration is dropped again.
At convergence the present phases satisfy the equality (their potential exactly matches the element combination) and the absent ones the strict inequality, which are the optimality conditions of the constrained minimization.
Because the phase set is a property of the converged real state, the implicit-function sensitivity is formed at fixed set and remains exact away from a phase-onset boundary, exactly as the active-element reduction already is.

Which species may condense is read from the data: a species carrying the CEA condensed-phase flag qualifies as a product only if its polynomial extends to combustion temperatures.
Graphite, valid to several thousand kelvin, is therefore a soot product.
A liquid fuel, whose polynomial stops near its boiling point, remains a feed that sets elements and the enthalpy datum but never appears as a product.
Qualification is a property of the data, not of the default slate: the automatic product slate is gas-only, so a condensed product must be named explicitly (``must_species=("C(gr)",)``) for a rich case to reach the sooting equilibrium rather than the infeasible gas-only system.
The equilibrium sound speed re-equilibrates the gas at the acoustic frequency and holds the condensed phase frozen, since a solid does not re-form on the wave time scale.
The condensed mass still enters the density, through the reduced gas mole count.

### Which sound speed the acoustics use {#sec-thermo-acoustic-sound-speed}

A wave compresses the gas, which displaces the equilibrium composition, and whether the composition follows depends on the chemical relaxation time against the acoustic period.
Letting it follow gives the equilibrium value, the low-frequency limit; holding it fixed gives the frozen value, the high-frequency limit.
The equilibrium value is the smaller of the two, since the dissociation a compression drives absorbs part of the work that would otherwise raise the pressure.

The recovered state carries the equilibrium value, and it is the right one at the frequencies a combustor oscillates at: the relaxation time of the heat-releasing chemistry is tens of microseconds against an acoustic period of milliseconds.
A case may ask for the frozen value instead, with `equilibrium(acoustic_sound_speed="frozen")` or the `acousticSoundSpeed` attribute of a case file.
The choice is case-wide and reaches the perturbation layer alone: the mean flow, the Mach number, and the choking condition of [choking](choking.qmd) keep the equilibrium value either way.
Holding the composition fixed is exactly $\mathrm{d}\ln n_j = 0$ in the equilibrium sound-speed sensitivity, which reduces it to $c^2 = \gamma R_{\text{mix}} T$ with $\gamma = c_p/(c_p - R_{\text{mix}})$ and $R_{\text{mix}} = R_u n_{\text{tot}}$, so the two share their treatment of any condensed phase.
The specific heat and the caloric partials of the acoustic table are re-derived from the selected sound speed, so the four stay mutually consistent.
The two values differ appreciably only where dissociation is strong; at a hydrogen-air flame temperature near 1650 K the frozen value exceeds the equilibrium one by about a tenth of a percent.

One consequence is worth stating.
With the frozen value selected, the storage block of the perturbation operator carries frozen thermodynamics while the mean Jacobian carries equilibrium ones, which is the intended physical picture but means the operator is no longer the exact linearization of the residual at finite frequency.
The zero-frequency limit is unaffected, since the storage vanishes there.

## The frozen, equilibrium, and marker closures {#sec-thermo-marker-closures}

Not every region of a reacting network is burnt: a pre-ignition passage carries unburnt reactants that must *not* be placed in chemical equilibrium, or the reaction would appear throughout the whole domain.
Three closure forms express this, and the network selects among them per edge.

1. **Frozen** — the unburnt reactant mixture, evaluated as a real gas of fixed composition with no reaction; the state upstream of a flame.
2. **Equilibrium** — the fully burnt state, in chemical equilibrium at the conserved $(\mathbf{Y}_{\text{el}}, h, p)$; the state downstream of a flame.
3. **Marker-gated** — a smooth blend of the two, selected by a transported *burnt marker*.

The burnt marker $b$ is itself a transported scalar, yet it answers a question of reach rather than conserving a physical quantity.
The question is whether this edge lies downstream of a flame, so the marker is not mass-averaged like the mixture fractions.
Instead the marker at a node saturates on any burnt inflow:

$$
b = 1 - \prod_i \bigl(1 - \theta_i\, b_i\bigr),
$$

where the product runs over the ports of the node, $b_i$ is the marker on port $i$, and $\theta_i \in [0, 1]$ is the smooth upwind indicator the scalar transport already carries (unity on an inflow, zero on an outflow).
Any burnt inflow ($\theta_i b_i \to 1$) saturates $b$ to one, while an all-fresh node returns $b = 0$ exactly (no numerical creep off zero).
This is the behaviour a mass average cannot provide.
Where burnt products mix with a fresh oxidizer, as in the quench of a rich-quench-lean combustor or in exhaust-gas recirculation, an average would dilute the marker below the gate.
It would then wrongly freeze a zone that must re-equilibrate, whereas the saturating form keeps the zone burnt, so the added air completes combustion.
The converged result is never a combination of fresh and burnt states, because **the marker is bimodal at convergence**: it settles to $b = 0$ on unburnt edges and to $b = 1$ on burnt ones.
Blending is what supplies the analytic continuity that complex-step differentiation demands.

The blend itself is a smooth gate $g(b)$, built so that $g(0) = 0$ and $g(1) = 1$ hold to machine precision.
A frozen edge is therefore *purely* frozen and a burnt edge *purely* equilibrium, the gate being active only while the solver is still discovering which edges are burnt.
Because it is a blend, the closure evaluates *both* legs on *every* marker-gated edge and then weights them.
The equilibrium leg therefore runs even where its weight $g(b)$ is zero, on an unburnt and possibly cold edge such as a preheated-air feed near $400\,\mathrm{K}$.
That solve must stay finite there too.
Over a rich product slate most species have a vanishing abundance at such temperatures, and their moles underflow to zero.
The element-potential kernel accordingly floors the mole fraction inside $\ln(n_j/n_\text{tot})$, which keeps the $n_j \ln(n_j/n_\text{tot})$ terms finite.
Without that floor, $0 \cdot \ln 0$ would seed the reduced Newton system with NaNs and abort the recovery (test: `test_kernel_cold_near_inert_mixture_stays_finite`).
The gate's slope $\mathrm{d}g/\mathrm{d}b$ is small at $b \in \{0, 1\}$, so at the converged state the marker is nearly decoupled from the acoustics.
It selects the closure without contaminating the linearized operator.
That holds whatever the nonlinear, flow-dependent transport law that sets $b$, since $b$ reaches the physical state only through the flat gate.

**An equilibrium flame sets the marker:** it writes $b = 1$ onto its genuinely downstream edge through its donor.
The test for lying downstream of a flame is therefore independent of how the edges were oriented.
Its linearization is zero, so the marker source is acoustically silent (tests: `test_auto_reacting_network_is_marker_gated`, `test_marker_self_corrects_any_seed`, `test_mean_flow_matches_hard_closure`, `test_marker_surfaced_and_species_blended`).
Two configurations follow from one closure, switched on different edges rather than built as two separate mechanisms.
The first holds equilibrium everywhere; the second is a frozen-to-equilibrium reactor element that imposes burnt products as its jump condition.

## What is deferred {#sec-thermo-deferred}

The present closure is equilibrium-based, and finite-rate chemistry is designed for but not yet built.
Along the intended path, the species become independent transported scalars, each with a chemical source supplied by a steady well-stirred-reactor element.
A Damköhler balance would then carry the frozen-to-equilibrium transition continuously, in place of the marker gate: frozen as the residence time tends to zero, equilibrium as it grows large.
Structurally the species set already admits the net production rates and their derivatives complex-analytically.
Since the reverse rates derive from the same species Gibbs energies used for equilibrium, the finite-rate model would relax exactly to the equilibrium one in the long-residence limit.
Until then, the marker gate is the current, equilibrium-based realization of the frozen/burnt distinction, and it is exact wherever the flame is thin compared with the network's elements.

By design the marker gate evaluates equilibrium on every edge of the network, although at convergence only the edges downstream of a flame element or a burnt inlet need the equilibrium values.
That costs extra work, and on a large network in which most states are unburnt the extra work can take a substantial share of the total solve time.
For networks of practical size, below some five hundred edges, the cost is not prohibitive.
The planned remedy is **tabulated equilibrium chemistry**.
It has been deferred because the direct implementation would remove the ability to introduce arbitrary streams of differing species, which the present approach supports.
An equivalent form that reads a table instead of solving a local equilibrium is nonetheless the next step for efficiency.

The unsteady response of a flame's heat release enters the acoustic layer as a prescribed source (see [dynamic sources](dynamic-sources.qmd)).
The reacting closure's caloric derivatives then supply the characteristic maps that turn the base Jacobian into the acoustic operator (see [perturbation network](perturbation-network.md#sec-perturb-one-operator)).
