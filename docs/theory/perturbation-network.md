# The perturbation network

The consistency goal that motivates the entire framework is realized in this document: **the operator assembled for the mean flow, differentiated at the converged operating point, *is* the acoustic network.**
One operator serves both problems — the steady balance and the linear acoustics — so that the care taken to keep every mean-flow residual smooth and complex-analytic is worthwhile a second time, as the exact linearization the acoustics require.
This document assembles that operator block by block and shows, for each block, whether it is *inherited* from the base Jacobian or *stamped* onto it.

The acoustic model is posed under three standing assumptions, stated once and relied on throughout.
First, the perturbations are *linear*, small departures about the converged mean state, so the operator is the Jacobian of the residuals at that state and nothing higher order.
Second, the fields are *time-harmonic*, with the convention $X'(t) = \Re\{\widehat{X}\,e^{\mathrm{i}\omega t}\}$.
That sign choice decides the stability convention, because a mode then grows when $\Im(\omega) < 0$ (see [analyses](analyses.qmd#sec-analyses-sign-convention)).
Third, the fluctuations on each edge are *plane waves*, the one-dimensional acoustics of a duct [@dokumaci_2021], so that the wave amplitudes of [characteristics](characteristics.md) are the natural per-edge coordinates.
This implicitly assumes that the frequencies of interest are below the cut-on frequency of the ducts in the network.
Nefes offers tools to report the network-wide cut-on frequencies to verify this.

## The one operator {#sec-perturb-one-operator}

The base of the acoustic operator is the mean-flow Jacobian itself.
At the converged operating point the solver holds $\overline{\mathbf{J}}$, the exact complex-step Newton Jacobian of the residuals, which the implementation names `J_alg` and this document calls the *algebraic block*.
The per-edge characteristic maps of [characteristics](characteristics.md#sec-char-network-maps) turn its rows into the zero-frequency acoustic jump conditions, with no re-derivation.
The full perturbation operator $\mathbf{A}(\omega)$ adds to this base the unsteady physics that a steady solve discards, and is given as:

$$
\mathbf{A}(\omega) \;=\; \overline{\mathbf{J}} \;+\; \mathrm{i}\omega\,\mathbf{M} \;+\; \mathbf{P}(\omega) \;+\; \mathbf{S}(\omega),
$$

where $\overline{\mathbf{J}}$ is the base (algebraic) Jacobian, $\mathbf{M}$ is the storage block of finite-volume compliance and inertance entering through $\mathrm{i}\omega$, $\mathbf{P}(\omega)$ is the propagation block of lossless-duct phase relations, and $\mathbf{S}(\omega)$ is the source block of prescribed unsteady feedback, through which the thermoacoustic coupling enters.
A boundary reflection closure, written onto the boundary rows, completes the assembly.
Each block is either *added* onto the rows $\overline{\mathbf{J}}$ already populates or *overwrites* a set of rows, and the sections below take them in turn.

The reduction at zero frequency is what makes the reuse exact.
As $\omega \to 0$ the storage term $\mathrm{i}\omega\mathbf{M}$ vanishes and every duct phase $e^{-\mathrm{i}\omega\tau} \to 1$, so the propagation rows collapse to plain wave-amplitude continuity and the operator returns the mean-flow Jacobian, given as:

$$
\mathbf{A}(0) \;=\; \overline{\mathbf{J}}
\qquad\text{(passive network)},
$$

which the assembly satisfies to the last bit (test: `test_zero_frequency_operator_equals_jacobian`).

That $\overline{\mathbf{J}}$ is the Jacobian of the *smoothed* residuals, whose switches carry the continuation's smoothing width (see [derivatives](derivatives.qmd#sec-smooth-error)).
A converged state satisfies those residuals at the width its solve closed on and at no other, so the operator is built at the width recorded on the solution, and the identity above is one between the operator and that state's own Jacobian.
Handed a state without a recorded width, the operator falls back to the width a default solve closes on.

One qualification applies: the identity holds for the *passive* network.
An active flame contributes a nonzero gain at zero frequency, $\mathbf{S}(0) \neq 0$, since the flame still responds to a steady perturbation.
With a source present, therefore, $\mathbf{A}(0) = \overline{\mathbf{J}} + \mathbf{S}(0)$, and only the passive blocks reduce to the bare Jacobian at $\omega = 0$.

## The storage block {#sec-perturb-storage-block}

A steady balance discards the time-derivative term of the conservation laws; the storage block restores exactly what that discarded, namely the compliance and inertance of an element's finite volume under an unsteady perturbation.
It enters the operator through $\mathrm{i}\omega$, so it is absent at zero frequency and grows linearly with it.

A lumped cavity is the archetype.
To the mean flow it is a wall — no mass crosses its face — but to the acoustics its volume stores mass compressibly, and its stamp is a compliance on the cavity's mass row, given as:

$$
\widehat{\dot m}' \;=\; -\mathrm{i}\omega\,C\,\overline{\varrho}\,\widehat{p}',
\qquad
C \;=\; \frac{V}{\overline{\varrho}\,\overline{c}^{\,2}},
$$

where $V$ is the cavity volume, $\overline{\varrho}$ and $\overline{c}$ the mean density and sound speed, and $C$ the acoustic compliance.
A length-bearing inline element contributes two kinds of stamp.
One is a compliance $\ell A/\overline{c}^{\,2}$ per port, distributed over its up- and downstream lengths; the other a series *inertance* $L_{\text{eff}}/A_{\text{ref}}$ on its pressure-drop row, referenced to the throat area.
A manifold chamber contributes instead the compliance $V/\overline{c}^{\,2}$ of its common volume.
Any end correction is carried by the effective length $L_{\text{eff}} = \ell_{\text{up}} + \ell_{\text{down}} + \delta_{\text{end}}$, so that the geometric length sets the propagation phase discussed below while the end correction enters here, in the inertance (tests: `test_cavity_storage_is_the_compliance`, `test_inline_compliance_and_inertance_entries`, `test_side_branch_helmholtz_resonance_frequency`).

## The propagation block {#sec-perturb-propagation-block}

To the mean flow a duct imposes no change, carrying the total pressure continuously from one end to the other.
To the acoustics it is *not* compact: a wave takes a finite time to traverse it, and that transit time enters as a phase.
The propagation block therefore *overwrites* the duct's continuity rows with the phase relations of its three characteristic waves.
The transit times of the downstream-acoustic, upstream-acoustic, and convected paths are given as:

$$
\tau_+ = \frac{L}{\overline{u} + \overline{c}},
\qquad
\tau_- = \frac{L}{\overline{c} - \overline{u}},
\qquad
\tau_u = \frac{L}{\overline{u}},
$$

where $L$ is the duct length and $\overline{u}$ the mean velocity, and the corresponding phase relations, diagonal in the wave amplitudes, are given as:

$$
\widehat{f}_1 = e^{-\mathrm{i}\omega\tau_+}\,\widehat{f}_0,
\qquad
\widehat{g}_0 = e^{-\mathrm{i}\omega\tau_-}\,\widehat{g}_1,
\qquad
\widehat{h}_1 = e^{-\mathrm{i}\omega\tau_u}\,\widehat{h}_0,
$$

where subscripts $0$ and $1$ denote the upstream and downstream faces and $\widehat{f}, \widehat{g}, \widehat{h}$ the downstream-acoustic, upstream-acoustic, and entropy amplitudes.
It can be interpreted directly: the downstream wave arrives at the far face delayed by its transit time and phase-shifted accordingly, and likewise for the upstream wave running back and the entropy spot convected along.
This is where the wave amplitudes of [characteristics](characteristics.md#sec-char-roles) are justified — the propagation is diagonal in $(f, g, h)$ and would be dense in any other basis — and any transported composition scalar convects with the entropy wave at $\tau_u$.
At a quiescent mean state the entropy path is stationary and its phase decouples.
The block likewise reduces to continuity at $\omega = 0$, consistent with a duct leaving the mean flow unchanged (tests: `test_meanflow_duct_tau_plus_phase`, `test_duct_scattering_is_lossless_phase`, `test_duct_entropy_phase_and_decoupling`).

## The source block {#sec-perturb-source-block}

The source block carries the one piece of physics that is genuinely *prescribed* rather than inherited: an element's unsteady feedback, of which a flame's heat-release response is the archetype.
Unlike the propagation and boundary blocks, it *adds* onto the rows the base Jacobian already populates rather than overwriting them, so it modifies — but does not replace — the element's mean-flow relation.
For a flame it enters on the downstream edge's total-enthalpy row with a factor $-\delta$, where $\delta = \overline{Q}/\dot m$ is the mean specific enthalpy rise, scaling the flame transfer function $\mathcal{F}(\omega)$ that maps a reference fluctuation to the heat-release response.
Because the transfer function need not vanish at $\omega = 0$, neither does the source block there, which is the qualification noted above.
The full form of $\mathcal{F}$, its $n$–$\tau$ and tabulated instances, and the reference it responds to are the subject of [dynamic sources](dynamic-sources.qmd).

## The boundary closure {#sec-perturb-boundary-closure}

A terminal edge has only one neighbour, so it is closed not by a jump condition but by a *reflection* relation between its outgoing and incoming waves, which overwrites the terminal row.
In the acoustic amplitudes this reflection is given as:

$$
\widehat{g} \;=\; R(\omega)\,\widehat{f} \;+\; R_s\,\widehat{h},
$$

where $R$ is the reflection coefficient, $\widehat{f}$ and $\widehat{g}$ the incoming and outgoing acoustic amplitudes, and $R_s$ an entropy-to-acoustic coupling present at some terminations.
The coefficient depends on the termination and, through the mean Mach number $M$, on the mean flow; the standard cases are collected as follows.

1. **Hard wall**: $R = +1$ (the velocity fluctuation vanishes).
2. **Open end**: $R = -1$ (the pressure fluctuation vanishes), or $R = -(1 - M)/(1 + M)$ with a mean flow.
3. **Anechoic**: $R = 0$ (no reflection).
4. **Impedance $Z$**: $R = (Z - \overline{\varrho}\,\overline{c})/(Z + \overline{\varrho}\,\overline{c})$.
5. **Choked-nozzle outlet**: the compact Marble–Candel reflection [@marble_candel_1977], $R = (2 - (\gamma-1)M)/(2 + (\gamma-1)M)$.

The choked-nozzle termination is the one that also carries an entropy coupling, given as $R_s = (\overline{c}/\overline{\varrho})\,M/(2 + (\gamma-1)M)$.
It converts an arriving entropy spot into a reflected acoustic wave, which is the compact-nozzle mechanism of indirect combustion noise, and the reason a reacting analysis cannot in general set $\widehat{h} = 0$ (see [identification](identification.md)).
In the limit $M \to 0$ the choked nozzle reduces to a hard wall, $R \to +1$ and $R_s \to 0$, as it must (tests: `test_terminated_duct_reflection`, `test_mean_flow_open_end`, `test_choked_nozzle_outlet_marble_candel`).

### Driving a composition wave at a feed

A transported composition scalar is its own characteristic, convecting with the entropy wave at $\tau_u$, so at a genuine inflow it may be *driven* just as the acoustic and entropy waves are.
Driving the mixture fraction of one declared stream imposes the physical **equivalence-ratio wave**: the driven stream's fraction is raised and the other streams present in the feed are lowered in proportion, so the perturbations sum to zero, $\sum_k \widehat{\xi}_k = 0$.
This trades one stream for another at constant total mass, so the wave carries no mass-flow and no pressure fluctuation.
Acoustically it is **silent** as it convects along a uniform duct, and it turns into sound only where the flow is accelerated, above all at a compact nozzle (the compositional-noise mechanism of [identification](identification.md)).
The sum-to-zero direction is essential.
Raising a single stream's fraction alone would instead be a spurious mass-loading mode, with all species scaled together and the mixture unchanged.
A premixed feed of at least two streams is therefore needed to carry the wave (tests: `test_equivalence_ratio_wave_is_silent`, `test_lone_stream_drive_is_rejected_as_loading_mode`).

## What is inherited and what is overwritten {#sec-perturb-inherited-overwritten}

The economy of the method is best seen by listing which rows the base Jacobian keeps and which the assembly replaces.

- **Inherited verbatim**: every element jump, conservation, and edge-advection row of $\overline{\mathbf{J}}$, reused unchanged as the algebraic content of the acoustics.
- **Added onto**: the storage block $\mathrm{i}\omega\mathbf{M}$ accumulates onto the conservation rows, and the source block $\mathbf{S}(\omega)$ onto the flame's energy row — neither disturbs the inherited entries.
- **Overwritten**: a duct's continuity rows become the propagation phases $\mathbf{P}(\omega)$, and a terminal row becomes its reflection closure.
  A transfer-matrix element's rows become its prescribed two-port relation (see [elements](elements.md#sec-elements-transfer-matrix)).
  Under an isentropic reduction the pin $\widehat{h}_e = 0$ replaces the entropy-transport rows.

The isentropic reduction warrants a remark, because it is the default for a purely acoustic study.
Pinning the entropy amplitude to zero on every edge, $\widehat{\varrho}' = \widehat{p}'/\overline{c}^{\,2}$, removes the convected wave and leaves a two-amplitude $(f, g)$ acoustics.
That is *exact* for the acoustic spectrum of a flow with no entropy sources, and it is what one wants when comparing against classical duct-acoustic results.
One class of edges is exempt from the pin: the energy rows immediately downstream of heat addition, active or steady.
A heat-adding element converts a mass-flow fluctuation into a temperature spot whose amplitude scales as $\widehat{u}/\overline{u}$, so the spot's convective flux survives the zero-Mach limit.
Pinning that row would replace the zero-Mach jump, with continuous $\widehat{p}$ and $\widehat{u}$ plus the heat-release source, by mass-flux continuity in which $\widehat{u}$ jumps by the density ratio.
Every resonance the temperature discontinuity takes part in would then be detuned.
Keeping the heat-addition energy rows physical while dropping the convected wave everywhere else is the standard acoustic network with a compact flame.
The assembly detects such elements by their mean total-enthalpy jump, which every adiabatic element conserves exactly (test: `test_passive_temperature_jump_keeps_the_zero_mach_velocity_continuity`).
It should be noted, however, that the reduction discards the entropy wave altogether, so it misses the indirect combustion noise that an entropy spot generates on reaching a compact nozzle — a distinction taken up quantitatively in [identification](identification.md) and [analyses](analyses.qmd).

## Transfer and scattering matrices {#sec-perturb-transfer-scattering}

Between any two stations the operator induces a two-port relation, and two equivalent forms of it are used.
The *transfer matrix* $\mathbf{T}(f)$ relates the flow variables at the two stations along their orientations, $\mathbf{v}_{\text{down}} = \mathbf{T}\,\mathbf{v}_{\text{up}}$, while the *scattering matrix* $\boldsymbol{\mathcal{S}}(f)$ relates the incoming waves to the outgoing ones, $\mathbf{w}_{\text{out}} = \boldsymbol{\mathcal{S}}\,\mathbf{w}_{\text{in}}$.
The two are inter-convertible closed-form rearrangements of the same information.
Both may be expressed in any of several *bases*: the characteristic amplitudes $(f, g, h)$, the velocity-normalized primitives, the network variables $(\widehat{\dot m}, \widehat{p}, \widehat{h}_t)$, or the Riemann normalization.
Each is a non-singular rescaling of the wave amplitudes, so a matrix converts between bases by a similarity built from the per-edge basis blocks.

Because the row and column order of either matrix is an arbitrary choice, this project fixes it once and reports every matrix in that order.
By default the transfer matrix uses the characteristic amplitudes of [characteristics](characteristics.md) as its variables, ordered downstream acoustic wave $\widehat{f}$, upstream acoustic wave $\widehat{g}$, then entropy or convected wave $\widehat{h}$.
It relates the upstream station $a$ to the downstream station $b$ along their orientations:

$$
\begin{bmatrix} \widehat{f} \\ \widehat{g} \\ \widehat{h} \end{bmatrix}_{b}
= \mathbf{T}(f)\,
\begin{bmatrix} \widehat{f} \\ \widehat{g} \\ \widehat{h} \end{bmatrix}_{a}.
$$

Under the isentropic reduction the entropy row and column are dropped and the two-port acts on $(\widehat{f}, \widehat{g})$ alone.
The other bases keep this same ordering after their rescaling, so the primitive basis reads $(\,\widehat{p}/\varrho c,\ \widehat{u},\ \widehat{\varrho}\, c/\varrho\,)$ with the pressure component first and the velocity second.

The scattering matrix orders its waves by station and, within a station, by travel direction.
The incoming waves are $a$'s downstream-running waves followed by $b$'s upstream-running waves, whereas the outgoing waves are $a$'s upstream-running waves followed by $b$'s downstream-running ones.
For the reduced $(\widehat{f}, \widehat{g})$ acoustics this reads

$$
\begin{bmatrix} \widehat{g}_a \\ \widehat{f}_b \end{bmatrix}
= \boldsymbol{\mathcal{S}}(f)\,
\begin{bmatrix} \widehat{f}_a \\ \widehat{g}_b \end{bmatrix},
$$

so reflection at $a$ occupies the first row and transmission to $b$ the second.
Written out, the four entries are the reflection and transmission coefficients of the two-port,

$$
\begin{bmatrix} \widehat{g}_a \\ \widehat{f}_b \end{bmatrix}
=
\begin{bmatrix} r_{+} & t_{-} \\ t_{+} & r_{-} \end{bmatrix}
\begin{bmatrix} \widehat{f}_a \\ \widehat{g}_b \end{bmatrix},
$$

where the subscript records the travel direction of the *incoming* wave the coefficient acts on:
$r_{+}$ reflects the downstream-incoming wave $\widehat{f}_a$ back into $\widehat{g}_a$ and $t_{+}$ transmits it through to $\widehat{f}_b$, while $r_{-}$ reflects the upstream-incoming wave $\widehat{g}_b$ back into $\widehat{f}_b$ and $t_{-}$ transmits it through to $\widehat{g}_a$.
The classic duct-acoustics ordering, which places the transmitted wave $\widehat{f}_b$ in the first row and takes incoming $(\widehat{f}_a, \widehat{g}_b)$ to outgoing $(\widehat{f}_b, \widehat{g}_a)$, is kept only for round-trips with external two-port data and is not the default.

An important remark is that a transfer matrix is a frequency-domain constraint between the two stations and **should not be interpreted as a causal input–output law**; it relates the linearized states at a frequency, nothing more.
These two-port views are what the transfer-matrix element embeds (see [elements](elements.md#sec-elements-transfer-matrix)) and what the identification procedure recovers from data (tests: `test_transfer_scattering_round_trip`, `test_basis_round_trip`, `test_quiescent_scattering_unitary`).

With the operator $\mathbf{A}(\omega)$ assembled, every acoustic question becomes a statement about it: its resonances are the frequencies where it is singular, a forcing drives $\mathbf{A}(\omega)\,\widehat{\mathbf{x}} = \widehat{\mathbf{b}}$, and its stability is read from where its determinant crosses the origin.
These are the [analyses](analyses.qmd), fed by the source models of [dynamic sources](dynamic-sources.qmd) and, when an element is unknown, by the [identification](identification.md#sec-ident-two-port) of its two-port from data.
