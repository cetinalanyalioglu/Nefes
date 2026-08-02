# The network abstraction

Every other part of the model is defined on the network abstraction: a fluid system is represented as a directed graph, and the physical model is a set of relations attached to that graph.
This document sets out what the graph is, what the quantities carried on it represent, and where the flow state is held.
It then fixes the sign convention that lets the solver run without knowing in advance which way the gas flows.
Finally, it shows that the abstraction requires a thermodynamic closure, without committing to a particular one.

## Standing assumptions {#sec-abstraction-assumptions}

The standing assumptions of the [overview](overview.qmd) carry over.
Two of them are specific to the network abstraction, and the sections that follow examine both:

1. **Port quantities are adequately described by their cross-sectional averages.** Each edge carries a single representative state for the average over its port. The profile-shape factor and the treatment of turbulence are developed with the governing equations ([edge-state closure](governing-equations.md#sec-govern-edge-closure); [turbulence](governing-equations.md#sec-govern-turbulence)).
2. **A thermodynamic closure supplies the state relations.**
   The abstraction requires a closure that returns the thermodynamic state, and its derivatives, from the carried variables.
   Whether that closure is a calorically perfect gas or a chemical-equilibrium mixture does not matter to it.

## The network as a directed graph {#sec-abstraction-graph}

A *flow network* is a directed graph whose nodes are *elements* and whose edges represent the shared cross-sections between them.
Elements are analogous to the volumes of the classical finite-volume (FV) method, and edges to the faces.
The network discretization therefore resembles a face-based finite-volume discretization, although the resemblance is conceptual only: unlike FV, the network carries no notion of spatial coordinates.

An *element* is a component (a nozzle, orifice, junction, plenum, boundary, or flame) modeled as a *control volume on which the governing conservation laws are applied*.
The FV method typically uses spatial gradients to relate the face values to the cell-centre values.
Absent a spatial coordinate, no such relation between element states and edge states is well defined.
In the edge-based network discretization that $\textsf{Nefes}$ uses, an element enforces relations across the state vectors of its incident edges only, and it carries no internal state.
The mean-flow layer solves the steady-state form of the governing equations, which reduces to a flux balance.
Such a balance is expressed naturally in terms of edge states.
Compliance and inertia in the perturbation layer arise instead from the transient term, and modeling them *does* require an element state.
The assumption of compactness resolves that, by restoring the storage terms to an element taken in the zero-volume limit ([governing equations](governing-equations.md#sec-govern-zero-volume); [perturbation network](perturbation-network.md#sec-perturb-storage-block)).

An *edge* represents a surface shared between two neighbouring elements, or between an element and the exterior.
It carries the *state vector* $\mathbf{x}_e$, and it has an area $A_e$.
The state vector is the minimal set of variables from which every other flow quantity on the edge can be recovered: density, velocity, temperature, sound speed, Mach number, and stagnation state.
That particular choice, and the recovery itself, are the subject of [state and recovery](state-and-recovery.qmd).

A network definition therefore consists of three parts: the element types with their parameters, the edge (port) areas $A_e$, and the connectivity.
The connectivity records which edges attach to which elements, and at which local ports.
Each element of degree $d$ numbers its incident ports $0, 1, \dots, d-1$.
That ordering matters wherever an element treats its ports asymmetrically, as a loss element or a junction does with its reference port.
The assembly therefore preserves the ordering from the network definition through to the residual.
Taken together, the connectivity is exactly a signed node–edge incidence: each edge is incident to two elements, entering one as an outgoing port and the other as an incoming port.
The sign of that incidence is the orientation factor introduced below.
The counting and assignment of equations on this incidence, and its storage as the sparsity pattern of the Jacobian, are treated in [equation structure](equation-structure.md).

## Edge quantities as section averages {#sec-abstraction-averages}

The state on an edge is a single set of scalars, yet the port it represents is a two-dimensional surface over which the flow is in general non-uniform.
The reconciliation is that each edge quantity represents the *cross-sectional average* over that surface.
We write the section (area) average of a field $\phi$ over a port of area $A$ as:

$$
\langle \phi \rangle \equiv \frac{1}{A}\int_A \phi\,\mathrm{d}A,
$$

where the integral runs over the port cross-section.
A network edge therefore carries one representative state for that average, as one-dimensional gas dynamics does at a single station, rather than a resolved profile.
One matter follows from that reduction: how a single state forms convected fluxes when the profile is non-uniform, which the profile-shape factor $\beta_\psi$ settles.
A second is the treatment of turbulence relative to the Reynolds stresses and to the fluctuation $X'$.
Both belong with the reduction from the integral conservation laws ([edge-state closure](governing-equations.md#sec-govern-edge-closure); [turbulence](governing-equations.md#sec-govern-turbulence)).

## Orientation and the sign convention {#sec-abstraction-orientation}

Each edge $e$ is given a reference *orientation* at build time, drawn from its *tail* element to its *head* element.
That orientation makes no physical claim: it does **not** assert that the gas flows from tail to head.
What it fixes is the meaning of "positive" for the signed edge quantities, namely the mass flow rate $\dot m_e$, the velocity, and the Mach number.
The orientation is the direct analogue of the outward surface normal chosen for a face in a classical finite-volume method.
It is fixed once, signed fluxes are measured against it, and its particular choice does not affect the result.
Should the converged solution return a negative $\dot m_e$, the gas flows opposite to the orientation.
The sign is therefore part of the solution rather than something prescribed.

To write an element's balance without reference to the global orientations, we introduce the orientation factor, defined as:

$$
\sigma_{P,e} =
\begin{cases}
+1 & \text{if } e \text{ points away from } P \text{ ($P$ is the tail)},\\
-1 & \text{if } e \text{ points towards } P \text{ ($P$ is the head)},
\end{cases}
$$

where $P$ is an element and $e$ an incident edge, so that $\sigma_{P,e}$ is precisely the sign of the signed node–edge incidence.
Then $\sigma_{P,e}\,\dot m_e$ is the mass flow *leaving* $P$ through $e$, whatever the global orientations are.
It is convenient to name the two signed fluxes explicitly:

$$
\dot m^{\text{out}}_{P,e} = \sigma_{P,e}\,\dot m_e,
\qquad
\dot m^{\text{in}}_{P,e} = -\sigma_{P,e}\,\dot m_e,
$$

where $\dot m^{\text{out}}_{P,e}$ and $\dot m^{\text{in}}_{P,e}$ are the mass flows out of and into element $P$ through edge $e$.
The role of $\sigma_{P,e}$ is exactly that of the outward-normal sign in a finite-volume scheme: it fixes the sign with which each face contributes to the balance of its cell.
An edge shared by two elements therefore enters their two balances with opposite signs, so mass is conserved across the shared face by construction.

A requirement follows, and the abstraction must *satisfy* it rather than merely assume it: the choice of edge orientations has no influence on the physical solution.
Reversing an edge negates its $\dot m_e$ and negates every $\sigma_{P,e}$ that refers to it.
The two negations must cancel throughout, so that the recovered pressures, temperatures, and flow magnitudes are unchanged.
A test checks this *orientation invariance* numerically rather than leaving it as an assertion (`test_edge_direction_invariance`).

## The thermodynamic closure {#sec-abstraction-closure}

The network abstraction is independent of the gas thermodynamics.
It requires only a *thermodynamic closure*, one that returns the thermodynamic state from the carried variables and the composition, together with its derivatives for the exact Jacobian.
Two closures are provided, and an element residual reads only the recovered state, never the closure that produced it (see [state and recovery](state-and-recovery.qmd#sec-state-recovery-closure)).

The first, and the simplest, is the *calorically perfect gas*, for which the state relations are given as:

$$
p = \varrho R T,
\qquad
h = c_p T,
\qquad
c^2 = \gamma R T,
\qquad
\gamma = \frac{c_p}{c_v},
$$

where $p$ is the static pressure, $\varrho$ the density, $T$ the static temperature, $h$ the static specific enthalpy, $c$ the speed of sound, $R$ the specific gas constant, $c_p$ and $c_v$ the specific heats at constant pressure and volume, and $\gamma$ their ratio.
It is a good approximation for air and for combustion products over moderate temperature ranges, and it makes the abstraction concrete.
Throughout the documentation we use the caloric constant:

$$
\Gamma \equiv \frac{c_p}{R} = \frac{\gamma}{\gamma - 1}
\qquad (\approx 3.5 \text{ for air}),
$$

where $\Gamma$ groups the combination of specific heats that recurs in the state recovery and the isentropic relations, and it is the natural constant in which the total-enthalpy and stagnation relations are most compactly written.

The second is a *chemical-equilibrium mixture*, in which the specific heats and the molar mass become temperature- and composition-dependent.
An equilibrium solve returns them, and each reacting edge additionally carries a transported composition.
Even so, the mixture enters the abstraction in the same form, as a recovered state and its derivatives.
Its construction is deferred to [thermochemistry](thermochemistry.md), together with the transported mixture fractions and the frozen and burnt closures.
The symbols used here and elsewhere are collected in the [nomenclature](../nomenclature.md).
