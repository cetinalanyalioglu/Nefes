## To implement

- [ ] Proper estimation of friction coefficient for the pipe element, could be Moody charts or some other correlation.
- [ ] Full-nozzle composite carrying both distinct area reductions of De Domenico Fig. 3 in one element: the sub-throat vena contracta (`A_min = Gamma*A_T <= A_T`, sets the effective throat / choke) *and* the recovery jet plane (`A_j = beta*A_2 >= A_T`). Existing `lossy_nozzle` has only `A_j`; `sudden_contraction` only a downstream-referenced vena contracta. Stage `A_1 ->isen-> A_T ->isen-> Gamma*A_T ->isen-> A_j ->Borda-> A_2` with `Gamma`, `beta` inputs (later geometry-derived, see `scratch/nozzle-shape-loss-prediction.md`).
- [ ] Combined linear+quadratic (Forchheimer) flow resistance: `linear_resistance` alone only captures the viscous low-flow regime and undershoots real screens/dampers at higher mass flow, while `loss` (quadratic) alone loses all acoustic resistance at the quiescent (M->0) limit; add a combined element (`dpt = a*mdot + b*mdot*abs(mdot)`) or a composite chaining the two existing atoms so both regimes and the quiescent damping hold together.
- [ ] We should support Cantera YAML, and do not have our own format for species library / mechanism files. Only the "thermo.inp" style input for species library, and Cantera style input for species library and mechanisms (mechanisms not implented yet)

## To document

- [ ] We would prefer numbered, hierarchical sections for ease in referencing
- [ ] "Solution variables and state recovery", the section describes the thermo derivatives for the case of perfect gas, but we'd like to see here how the equilibrium solver gets into play through derivative (without going into internals of equilibrium solver)
- [ ] A proper flowchart for mean flow solver

## To verify

- [ ] Add a test workflow: `.github/workflows` runs the linter and builds the docs, but the suite has never run anywhere but a development machine, which is what let a moved example case, a stale notebook call and three packaging faults sit unnoticed.

## To brainstorm

- [ ] We reject BC's when there is no absolute pressure reference from any of them. For such cases, would it work if we had an absolute pressure reference at some arbitrary edge state in the domain? If so, we could let the user enforce absolute pressure at exactly one edge.
- [ ] Balance/scale the perturbation operator `A(omega)` before *factorization* (the equilibration in `eigenmodes._ResidualScale` currently only rescales the residual measure), or nondimensionalize omega by a reference `c/L`, so the dominant boundary/regularizer entries no longer swamp the rest and the sparse solves themselves are better conditioned. Note: a similarity transform preserves eigenvalues, so it improves conditioning but does not thin the dense convected spectrum (that stays the Nyquist regime).

## To discuss

- [ ] "C_c" and "C_d" (discharge coefficient) distinction, we should made it clear. And if we not do so already, we should start supporting "C_d".
- [ ] We have a nice way of accessing and bundling a generic species library. How about viscosity and such transport properties? How can we handle this? How does NASA CEA and Cantera handle this?

## To test

## Issues

- [ ] Compiled backend, the cost of a crossing: the compiled build is ~4.2x numba on the warm reacting closure (6.06 us vs 1.44 us) and the cause is values becoming Python objects at layer boundaries, not arithmetic and not (mostly) inlining. Measured by declaration, same work each time: a declared call costs 2.3 ns, a declared call returning a tuple 91 ns, a call to a routine the `.pxd` does not cover 583 ns. The Newton loop is now **1.12x** (326 ns vs 365 ns per iteration) after its constants were declared as C globals; it was 1.54x while `RU`, `TOL`, `MAX_ITER`, `MOLE_FRAC_FLOOR` and `CONDENSED_INCLUDE_TOL` were still fetched from the module dictionary. So the arithmetic core is at parity and the whole remaining gap is in the layers around it. Identified above it, per closure call: `_attach_equil_imag` is undeclared and boxes seven arrays (~580 ns, the largest single item); four or five tuple returns (~400 ns); the bundle accessors returning several memoryviews at once; `kzeros` for `b0` and `nj_init` (~180 ns each vs ~14 ns jitted). Realistic target 1.5-2x, not parity. `_attach_equil_imag` is **done**: the dtype question moved into `_prim` as `kiscomplex` / `kimag` / `kcomplex`, three-line primitives the compiler answers, which let the splice become a declared routine writing into caller-owned space (complex-step closure 11.50 -> 8.07 us, a 15-element reacting solve 27.6 -> 25.4 ms, 3.54x -> 3.39x). Remaining and unclaimed: the tuple returns still in the chain, the bundle accessors handing back several memoryviews at once, and `kzeros` for `b0` / `nj_init`. Note only ~a quarter of the gap is attributed to anything specific, so the rest needs finding before 1.5-2x is more than an extrapolation. See `docs/design/compiled-backends.md` s'What the remaining gap is'.

- [ ] The equilibrium element-balance block could also exploit the sparsity of the element matrix (compacting `Af` by species). Measured at 1.21x on one solve at six elements but 0.94x at three, where the compaction costs more than the products it skips; revisit if element counts above six become common.
- [ ] Type hinting is pretty much missing from the entire codebase, and we'd prefer good type hinting to be present.
- [ ] The LaTeX rendering, especially inline rendering in Quarto docs still has a large font size, we need to reduce this a bit.
- [ ] In notebooks, we seem to have too many imports from our package, looking a bit intimidating. It is too much for the user, and perhaps some functionality could be offered as class methods? We should discuss.
- [ ] We don't have any mechanism to prevent connecting incompatible elements with each other - see the guardrails we put in the UI. Perhaps we were too strict, this is open to re-evalute.
- [ ] UI/solver parity: the solver's `CHECK_CONNECTED` rejects multiple disconnected sub-networks, but the UI validity pass only flags fully-isolated nodes. Add a connected-components check to the UI so a UI-valid model can't fail on solve.

## Deferred

- [ ] Frequency-dependent radiation / reservoir outlet BCs: a small library of named analytic radiation-impedance constructors returning `Z(omega)` callables for `PerturbationBC.impedance` (auto-converts to `R`). Unflanged open end (Levine–Schwinger low-`ka`: `Z/(rho c) ~= (ka)^2/4 + i*0.6133*ka`), flanged/baffled-piston (`(ka)^2/2 + i*0.82*ka`), and jet-pipe with mean flow (Munt/Rienstra, Mach/Strouhal-dependent). Keep each analytic in `omega` so it continues off the real axis and works with the contour eigensolver; tabulated/measured radiation data must go through the AAA/barycentric rational fit first (else Nyquist / forced-response only). Replaces the constant `open_end` / `mean_flow_open_end` reflections for realistic open outlets.
- [ ] Condensed-phase equilibrium *products* (soot/graphite, condensed oxides). v1 products are gas-only (`SpeciesSet.product_mask`); condensed species are feed-only (set elements + enthalpy, masked out of the burnt slate). Related edge case: an auto-slate feed element with no gas product (a metal) leaves the burnt solve unbalanced.
- [ ] Compositional ("indirect") noise -- one gap remains. It is already captured wherever the linearization is inherited: `J_alg` carries composition->acoustic at a flame, an area change, and the inherited `choked_nozzle_outlet` element (its critical-mass-flux row is complex-stepped through composition -> the `R_xi` column for free); and scalar *ports* now read out in the scattering matrices (`response.py`). Open: the hand-written analytic compact closures (`PerturbationBC.choked_nozzle`/`constant_mass_flow`) drop `R_xi` (flagged by `CompositionalNoiseWarning`) -- complex-step the closure's composition dependence to restore it. Theory: Magri JFM 2016.
- [ ] Non-compact / through-throat nozzle-response solver: integrate the linearized-Euler perturbation ODEs through the `M(x)` profile with the M=1 sonic-regularity (L'Hopital) condition (Stow-Dowling / Duran-Moreau). Handles the sonic throat the transit-time network model cannot (`tau_- = L/(c-u) -> inf`), and is the proper distributed-source compositional-noise route. The deferred supersonic / M=1 scope.
- [ ] Re-order algorithm - deferred because current solvers do not utilize this
- [ ] Composite-element follow-ups (the v1 build ships Part-I/II append-at-tail): (a) bandwidth-aware renumber of expanded internals into the Solve space (gated on the re-order algorithm above; `splu` re-permutes so append is harmless today -- `scratch/composite-elements.md` Part III); (b) Class-3 sub-network composites (branching internals via the indexed port-wiring table -- `transfer_matrix` across a branch point already warns, use `multiport_scattering_matrix`).
- [ ] Heated finite-volume element's independent energy store: a finite-volume flame / heated plenum carrying its own energy DOF that couples the energy/transport row to `S(omega)` (the thermal capacitance the lumped flame neglects). Not a frozen-mean `M` stamp -- the energy "row" is the per-edge transport equation, and it needs finite-volume-flame mean geometry; gated on that design. See `scratch/inertance-end-correction-theory.md` s3.3 (the doc's own deferred item).
- [ ] `perturbation_response(freeze=...)`: a lossless frozen termination (closed stub) is ill-conditioned at its resonance (real-axis pole). Add optional auto-regularization (small wall loss / pole-skip).
- [ ] Parameter API step 4 (canonical-store flip): make the named-parameter dict the stored truth on every spec and `fparams` a derived, invalidatable cache. Guard with a per-kind projection round-trip invariant plus the complex-step safety sweep; pays down the composite/taper IO round-trip debt and is prerequisite work for subnetworks. See `docs/design/parameters.md`.
- [ ] Parameter API step 6 (subnetworks): recursive node type (named dict + children) with hierarchical addressing (`can[3].injector.orifice.throat_area`) and template/instance overlays; settle the repeated-instance address syntax (`can[3]` vs `can.3`) before landing. Requires the store flip above.
