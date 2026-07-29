# Scope and limitations

Stating the boundary of a method's validity is part of stating the method.
This document collects in one place the scope boundaries and approximations noted in passing throughout the theory.
Each limitation below is one of two kinds.
A *scope boundary* is a regime the present version does not attempt; a *bounded approximation* is a model accurate to a stated order, with a designed path to exactness.
None is a hidden assumption, and the intent is to draw the edge of the tool plainly, so that a result is trusted exactly as far as it should be.

## Mean-flow scope {#sec-limits-mean-flow}

The mean-flow model is restricted to subsonic operation, flowing or quiescent, up to a sonic throat.
Choking to $M = 1$ at a narrowest section is fully in scope, and emerges from the element rows (see [choking](choking.qmd)).
What is deferred is *supersonic flow inside the domain*, and the structures that accompany it.
A *resolved* normal shock standing in a diverging passage, and a declared supersonic exit, require an internal shock-position degree of freedom.
That degree of freedom is the counterpart of the self-vacating row a supersonic inlet would carry, and it is designed but not built.
A normal shock inside a single *compact* diverging element is nonetheless carried in lumped form.
The element's choked total-pressure drop represents it, and the implied shock strength follows from the Rankine–Hugoniot relations in post-processing.
A post-solve check warns when the converged loss exceeds what any interior shock could produce, which is the supersonic-exit regime (see [choking](choking.qmd#sec-choking-internal)).
An emergent supersonic converging–diverging nozzle is not impossible in principle.
It is deferred because it needs that additional unknown, not because the formulation forbids it, and the same enrichment is what finite-frequency acoustics of shocked nozzles will require.

A second, milder bound is that the sudden-contraction and Borda-expansion pressure heads use the incompressible reduction of the momentum balance, accurate to $\mathcal{O}(M^2)$ (see [elements](elements.md#sec-elements-sudden-area)).
A dedicated contraction element that resolves the vena-contracta state, and so stays exact at higher Mach number, is planned but not present.

## Reacting-flow scope {#sec-limits-reacting-flow}

The reacting closure is equilibrium-based: the frozen, equilibrium, and marker-gated closures of [thermochemistry](thermochemistry.md#sec-thermo-marker-closures) are built, but finite-rate chemistry is not.
Where equilibrium is enforced, the model assumes the local mixture has reached chemical equilibrium.
For low-Mach devices that is often adequate for the major heat-release chemistry, although formation rates differ widely across species.
Nitric oxides (NOx), for example, are kinetically slow, and equilibrium estimates of their levels may not be appropriate even when the bulk flame temperature is well captured.
The frozen-to-burnt switch is realized through the marker gate rather than a residence-time balance, and that gate approach assumes that the flame is thin compared with the network elements.
Each lumped element also assumes perfect mixing of its incoming streams into one outlet state (see [transport](transport.qmd)), which may or may not represent the geometry of interest.

The equilibrium closure, including its condensed-phase soot products, is intended for oxidiser-bearing mixtures.
Any blend from lean through stoichiometric and deep into the rich, sooting regime is in scope, and converges reliably.
The one composition it does not solve reliably is a mixture with essentially no oxidiser, a pure fuel driven to equilibrium as in a cracking or pyrolysis passage.
There, almost every carbon atom condenses to soot and the remaining gas collapses toward a single species, and that limit leaves the equilibrium system degenerate.
Such a state is reachable, in an equilibrium region fed only by fuel, so it is a genuine boundary rather than an abstract one.
When a network reaches it, the solve reports a clear non-convergence rather than a silent or misleading result.
A related subtlety is that the reacting closure equilibrates at constant enthalpy, that is adiabatically, which is the combustion setting.
The *isothermal* equilibrium a heated cracking duct would need, holding the passage at a set temperature, is not expressed as a network element.
Pure-fuel pyrolysis is therefore outside the present reacting scope; the accompanying note in the repository records the mechanism and the path to lifting it.

## Acoustic-model scope {#sec-limits-acoustic-model}

Before the specific bounds, the premise beneath all of them: the acoustic layer is *linear*, and its perturbation is an infinitesimal one.
The consequence worth recording here is one the mean flow inherits.
The state the solver converges is the steady operating point, and it coincides with the temporal mean of the unsteady flow only to the order the linearization retains.
Averaging the exact balances leaves the correlation sources $\overline{\varrho' u'}$, $\overline{p' u'}$, and the like, which are quadratic in the fluctuation and are therefore dropped (see [governing equations](governing-equations.md)).
At finite amplitude those sources bias the observed mean away from the steady solution.
The bias grows with the square of the amplitude, and concentrates in the elements whose losses are quadratic in the velocity.
What the tool therefore predicts is whether a mode grows, not the amplitude at which its growth arrests, nor the mean state a saturated oscillation settles into.
A measurement taken on a strongly oscillating rig is not the state this mean flow computes.
The intended path is the amplitude-dependent describing function.
Retaining the correlation sources and evaluating the dynamic sources of [dynamic sources](dynamic-sources.qmd) at a prescribed amplitude turns the same operator into a saturation condition, and the source block already has the shape needed to carry it.


The compositional or indirect noise coupling $R_\xi$ [@magri_2016] is retained everywhere the acoustic linearization is inherited from the mean-flow kernel.
It is dropped by the hand-written analytic terminal closures for a choked-nozzle or constant-mass-flow outlet, which carry the entropy coupling $R_s$ but no composition column.
The solver raises a warning precisely when a reacting flow meets such a closure, so the gap is reported rather than silent (see [dynamic sources](dynamic-sources.qmd)).


The automatic de-normalization of a flame's mean heat release is exact for the perfect-gas heat-release flame, which carries its power as a parameter.
For every other flame it uses the sensible-enthalpy rise $\dot m\,\overline{c}_p\,\Delta T$, and is accurate only to $\mathcal{O}(M^2)$; supplying the mean heat release explicitly removes the approximation (see [dynamic sources](dynamic-sources.qmd)).

## What is exact {#sec-limits-what-is-exact}

Against these bounded approximations it is worth restating plainly what carries *no* approximation, so the edge is not mistaken for the whole.
**The Jacobian is exact to machine precision,** obtained by complex-step differentiation of analytic residuals rather than by finite differences (see [complex-step](../design/complex-step.qmd)).
Exactly linear and globally conservative, the mean-flow mass balance is joined by an energy transport that is exact up to the quadratically small smoothing of the upwind weights (see [transport](transport.qmd)).
The isentropic and choking rows reproduce the classical compressible-flow relations exactly in the subsonic regime, to the order of the fixed complementarity smoothing (see [choking](choking.qmd)).
Turning the base Jacobian into the acoustic operator, the characteristic maps are the exact linearization of the state definitions, invertible at every physical state (see [characteristics](characteristics.md)).

In summary, the subsonic equilibrium-reacting mean flow, together with the acoustics linearized about it, forms a complete and internally exact core.
Around that core sit a small number of named, bounded approximations, each with a designed path to removal.
Two scope boundaries remain firm: supersonic internal flow, and the finite-amplitude response beyond the linear one.
The validation part collects the evidence that the core performs as claimed.
