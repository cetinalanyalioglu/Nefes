# Modeling guide

This guide relates a physical component to the network element that represents it, the component being an orifice, a valve, a nozzle, or a swirler.
A user who knows a component's catalogue data can then choose the right element and supply the right numbers.
It is a companion to the [element reference](atomic-elements.md) and the [elements](../theory/elements.md) theory.
The reference states each element's parameters, the theory derives its residual, and this guide maps real hardware onto them.
Two decisions determine every mapping: *how much total pressure a restriction removes*, and *at which pressure a boundary is set*.
Getting those two right is most of correct modeling.

## The two questions a restriction answers

Every flow restriction in a network answers two questions, and a correct model answers both.
The first is *how much total pressure it removes* at a given flow — its loss characteristic — which sets where the flow settles.
The second is *whether it can choke* — whether the flow through it saturates when the pressure ratio is large enough — which sets its behaviour at high drop.
A component's catalogue data usually answer the first question, through a loss coefficient, a discharge coefficient, or a flow factor, and say nothing about the second.
The framework supplies the choking behaviour automatically wherever a passage reaches a sonic throat (see [choking](../theory/choking.qmd)).
The modeling task is therefore mainly to translate the catalogue loss into the right element and coefficient.

## Static versus total pressure

The single most useful picture to keep in mind is the distinction between static and total pressure across a restriction.
Total pressure is the quantity a loss consumes: an ideal, loss-free restriction conserves it, and a real one destroys an amount set by its loss characteristic.
Static pressure, by contrast, can *rise* through a restriction even as total pressure falls.
A sudden expansion shows this most clearly: the flow decelerates and recovers static pressure while losing total pressure to turbulence.
The framework's loss elements are therefore written as total-pressure relations, and its boundary conditions are careful about which pressure they pin.
An inlet drawn from a reservoir constrains total pressure, whereas an outlet discharging to the atmosphere constrains static pressure (see [elements](../theory/elements.md)).
Reading a catalogue number correctly means knowing which pressure it refers to and where it was measured, and the mapping below assumes total-pressure loss unless stated.

## Orifices, valves, and filters

An orifice plate, a throttle valve, a filter, or a screen is characterized by a single loss coefficient referenced to a dynamic head.
Each maps directly onto the concentrated **loss** element, whose residual removes $K_L$ dynamic heads of total pressure and opposes the flow in either direction (see [elements](../theory/elements.md#sec-elements-loss-family)).
The coefficient $K_L$ is the catalogue loss coefficient.
Where the datum is a *discharge coefficient* $C_d$ instead, the two are related through the effective area the jet contracts to.
An orifice that both contracts and dumps its jet downstream is more faithfully built as a **sudden contraction followed by a sudden expansion**, the composite that the [composite elements](composite-elements.md) reference provides ready-made.
A valve whose loss varies with its setting is the same element with a setting-dependent $K_L$.
A screen or perforate may have a resistance that is *linear* in the flow, which matters at low speed and in the acoustics.
It is then the **linear resistance** element rather than the quadratic loss, because a linear resistance stays active even at vanishing mean flow.

## Nozzles and area changes

A smooth contraction or diffuser that changes area with little loss is the **isentropic area change**.
It conserves total pressure until its small port chokes, and then admits the lumped normal-shock drop from the same row (see [choking](../theory/choking.qmd)).
An abrupt area change is the **sudden area change**.
It is lossy in expansion, by the Borda–Carnot amount a momentum balance fixes without any empirical constant, and nearly loss-free in contraction up to a vena-contracta coefficient the user may set.
Modeled with a pressure outlet, a converging nozzle discharging to a back pressure chokes at the critical pressure ratio on its own.
A component known only by its throat area, and assumed to run choked, is the compact **choked-nozzle outlet**, which pins the outflow to the critical mass flux.
For acoustic work a length-bearing passage should be given its length, since the length sets the propagation phase even when it is inert to the mean flow (see [perturbation network](../theory/perturbation-network.md#sec-perturb-propagation-block)).

## Junctions, and choosing the loss closure

Where several streams meet or split, use a **junction**: the single variable-port manifold that merges and distributes while respecting the second law at any port Mach number (see [elements](../theory/elements.md#sec-elements-junctions-splitters)).
It ties the ports to a common effective total pressure, charging each branch a loss.
The node total pressure therefore never rises above the feeds, and entropy production stays non-negative whatever the port Mach numbers.
The loss is set one of two ways.
With no per-branch data, `recovery` sets a geometry-free loss between the best and worst merges the streams allow.
At $1$, the default, it removes only each inflow's excess over the weakest feed, so the outlet leaves at the minimum inflow total pressure, which is the least the second law permits.
Distributing a single inflow, that is an isentropic split.
At $0$ each inflow gives up its whole dynamic head, the full dump loss of a plenum.
That is the most dissipative and the best conditioned, and at low Mach number it ties a common static pressure: the classical header.
At the default $\sigma = 1$ the element adds no flow resistance of its own, so the network must pin the flow split.
Merging is then well posed only when a mass-flow inlet or a branch resistance pins every inflow's rate, and two bare total-pressure feeds on the node leave the split under-determined, which the solve warns about.
Lower `recovery` toward $0$ for the robust dump when the feeds are not otherwise pinned: each inflow's dump term is then a self-supplied resistance, so it converges on any wiring.
When the junction geometry is known, pass tabulated loss coefficients through `K` instead.
Each branch is then charged $K_k\,\tfrac12\varrho_k u_k^2$ on its own dynamic head, sign-symmetric so both the combining and the dividing branch dissipate, with $K = 0$ the exact lossless limit.
The two settings worth naming have their own constructors, which state in the model what the numbers would otherwise leave unsaid.
A **lossless splitter** (`lossless_splitter()`, the junction at $K = 0$) suits a distribution plenum that gives every branch the feed's own total pressure.
An **ideal mixer** (`ideal_mixer()`, the junction at $\sigma = 1$) suits a merge that generates the least entropy the second law allows.
Reach for the general `junction` where the closure is the point of the model: a tabulated $K$, a per-branch recovery, a partial dump, or the static-pressure header.
A divider whose split is imposed rather than discovered is the **forced splitter**, which fixes the branch fractions and keeps total-pressure continuity on the one free branch.

## Loops need resistance

When the topology closes a loop, every connection carrying flow around that loop must have a real resistance, a pipe or a loss, not a bare lossless link.
A ring of junctions tied to one another by resistance-free connections has no unique steady flow.
A circulation can run around the loop without changing any node's pressure or upsetting any mass balance, so the mean-flow equations leave the size of that circulation undetermined.
The solver has nothing to pin it to, and can grow the circulation until the connecting passages run far past the speed of sound.
Such a non-physical result indicates the missing resistance rather than a fault in the solver.
The remedy is to model the loop the way the hardware is built.
An interconnector tube between combustor cans, a balance pipe between manifolds, or a bypass line is a **pipe**, carrying friction and length, or at least a **loss**.
The small pressure differences that actually drive the flow then set it.
A physical loop always carries resistance; leaving it out is the modeling error, and giving the connectors their resistance both restores a unique solution and keeps it comfortably subsonic.

## Where the orifice analogy ends

Some components resist the orifice picture, and it is worth knowing the limits.
An axial swirler loses total pressure not by a sudden-expansion mechanism but by turning the flow and shedding swirl.
Its loss is therefore not the Borda–Carnot amount, and its two questions, loss and choking, separate in a way a plain loss element does not capture.
A loss element with a measured coefficient represents it, on the understanding that the model reproduces the pressure drop but not the swirl physics.
Fuel injectors, and the coupling between a component's loss and its downstream dumping, are similar.
The framework represents their steady pressure drop faithfully, and their unsteady response through a dynamic source (see [dynamic sources](../theory/dynamic-sources.qmd)).
It does not represent the internal aerodynamics that set those numbers, which remain a modeling input rather than a prediction.

## The practical recipe

The mapping from a catalogue datum to a network element reduces to a short recipe.
First, identify what the datum characterizes — a loss coefficient, a discharge coefficient, a flow factor, or a geometry — and which pressures it relates.
Second, choose the element whose residual matches that characterization.
A loss element suits a coefficient-based restriction, an area-change element a geometric one, a boundary element a termination, and a junction a meeting of streams.
Third, translate the datum into the element's parameter, converting a discharge coefficient or flow factor into the loss coefficient the element expects.
Supply a length as well, if the acoustics will use the component.
Finally, let the solver discover the flow directions, the choke points, and the operating state.
Check the converged result against the component's expected behaviour rather than prescribing it, which is the discovery-over-prescription stance the whole framework is built to support (see [the design philosophy](../design/philosophy.md)).
