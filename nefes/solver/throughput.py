"""Bound on the mass flow a network can pass, used to size the mean-flow seed.

The compiled reference flow ``prob.var_scale[0]`` is estimated from the boundary pressure drop
across an edge of median area, so it does not see a restriction: on a throttled network it can
exceed the flow the network actually passes by one to two orders of magnitude, and the seed built
from it starts the iteration far above any physical state.
This module estimates the same quantity from the areas instead, and exports:

``throughput_bound``  the most mass flow the network can carry, from its areas and boundary states
``seed_mdot_scale``   the flow scale the mean-flow seed is built from, being the smaller of the two

Nothing here enters a residual: the estimate only sets where the iteration starts.
"""

from typing import Dict, List, Sequence, Tuple

import numpy as np

from ..elements.ids import FLAME_HEAT_RELEASE, MASS_FLOW_INLET, P_OUTLET, PT_INLET
from ..thermo.api import EQ_KERNEL

# Fraction of the compiled reference below which the seed scale is never set.  Shrinking the seed
# helps a network whose flow is set by an area, and hurts one whose flow is set by friction, where
# the areas bound nothing and the estimate collapses far below the real flow.  Measured across the
# example models, 0.3 recovers every restriction-limited case while leaving the friction-limited
# ones converging in their present iteration counts; smaller floors start costing convergence.
SHRINK_FLOOR = 0.3

# Heat-capacity ratio assumed where the compiled thermodynamic constants do not yield one, as for a
# gas model that carries no single cp.  Only the critical-flux estimate uses it, whose sensitivity
# to gamma is weak (the flux varies by ~5% between 1.2 and 1.67).
DEFAULT_GAMMA = 1.4

# Cap on the number of augmenting paths taken when accumulating the throughput, so a pathological
# graph cannot spin.  Reaching it under-states the bound, which only shrinks the seed further and
# is the forgiving direction; the floor above bounds how far.
_MAX_AUGMENTATIONS = 4


def _boundary_states(prob) -> List[Tuple[float, float]]:
    """(pressure, total enthalpy) pairs carried by the network's pressure boundaries.

    Both boundary kinds hold their pressure at the first parameter slot and their total enthalpy at
    the second; the specified temperature is converted to an enthalpy when the network is compiled.
    """
    ptr = np.asarray(prob.npar_fptr)
    npar_f = np.asarray(prob.npar_f)
    rid = np.asarray(prob.node_rid)
    out = []
    for n in range(prob.n_nodes):
        if int(rid[n]) in (PT_INLET, P_OUTLET):
            base = int(ptr[n])
            p, h_t = float(npar_f[base + 0]), float(npar_f[base + 1])
            if p > 0.0 and h_t > 0.0:
                out.append((p, h_t))
    return out


def _critical_flux(p_t: float, h_t: float, cp: float, R: float) -> float:
    """Mass flow per unit area an edge passes at a sonic throat fed from ``(p_t, h_t)``.

    The stagnation temperature comes from the enthalpy the boundary carries, ``T_t = h_t / cp``,
    which holds for the perfect gas this estimate is used on.  Returns ``inf`` where the constants
    do not give a temperature, so the bound falls back to the caller's own estimate.
    """
    if not cp > R > 0.0:
        return float("inf")
    T_t = h_t / cp
    if not np.isfinite(T_t) or T_t <= 0.0:
        return float("inf")
    gamma = cp / (cp - R)
    if not np.isfinite(gamma) or gamma <= 1.0:
        gamma = DEFAULT_GAMMA
    exponent = (gamma + 1.0) / (2.0 * (gamma - 1.0))
    return p_t / np.sqrt(R * T_t) * np.sqrt(gamma) * (2.0 / (gamma + 1.0)) ** exponent


def _accumulated_capacity(n_nodes: int, arcs: Sequence[Tuple[int, int, float]], sources, sinks) -> float:
    """Total capacity that can be carried from ``sources`` to ``sinks`` over ``arcs``.

    Each arc carries its capacity in both directions, since which way a branch runs is an output
    of the solve rather than an input.  The value is accumulated one shortest augmenting path at a
    time (Ford & Fulkerson's method, taking the shortest path as Edmonds & Karp do), and by the
    max-flow/min-cut theorem it equals the smallest total capacity of any set of arcs whose removal
    separates the sources from the sinks.  That is the quantity wanted: a single tight edge limits a
    series path, and does not limit a network that can route around it.
    """
    capacity: Dict[Tuple[int, int], float] = {}
    adjacent: List[List[int]] = [[] for _ in range(n_nodes + 2)]
    source, sink = n_nodes, n_nodes + 1

    def add(u: int, v: int, c: float) -> None:
        if (u, v) not in capacity:
            adjacent[u].append(v)
            adjacent[v].append(u)
            capacity[(u, v)] = 0.0
            capacity.setdefault((v, u), 0.0)
        capacity[(u, v)] += c

    for u, v, c in arcs:
        add(u, v, c)
        add(v, u, c)
    unbounded = sum(c for _u, _v, c in arcs) + 1.0  # more than the network could ever carry
    for s in sources:
        add(source, s, unbounded)
    for t in sinks:
        add(t, sink, unbounded)

    total = 0.0
    for _ in range(_MAX_AUGMENTATIONS * (n_nodes + 2)):
        #  breadth-first search for the shortest path with capacity left on every arc
        parent: Dict[int, int] = {source: -1}
        frontier, reached = [source], False
        while frontier and not reached:
            nxt = []
            for u in frontier:
                for v in adjacent[u]:
                    if v not in parent and capacity.get((u, v), 0.0) > 1e-15:
                        parent[v] = u
                        if v == sink:
                            reached = True
                            break
                        nxt.append(v)
                if reached:
                    break
            frontier = nxt
        if not reached:
            break
        path, v = [], sink
        while parent[v] >= 0:
            path.append((parent[v], v))
            v = parent[v]
        carried = min(capacity[(u, w)] for u, w in path)
        for u, w in path:
            capacity[(u, w)] -= carried
            capacity[(w, u)] = capacity.get((w, u), 0.0) + carried
        total += carried
    return total


def throughput_bound(prob) -> float:
    """Most mass flow the network can pass, or ``inf`` where its areas do not bound one.

    Every edge passes at most its own area times the critical mass flux, and the network at most
    the tightest cut between its feeds and its outlets.  Each pressure boundary contributes the
    critical flux of its own stagnation state and the largest is taken, so the result stays an
    upper bound on a network whose feeds differ.

    Returns ``inf`` when the network has no pressure boundary, no usable area, or no path from a
    feed to an outlet, which is the caller's signal to keep its own estimate.

    See Also
    --------
    seed_mdot_scale : the flow scale built from this bound and the compiled reference.
    """
    states = _boundary_states(prob)
    if not states:
        return float("inf")
    tf = np.asarray(prob.tf, dtype=np.float64)
    cp, R = float(tf[0]), float(tf[1])
    flux = max(_critical_flux(p, h, cp, R) for p, h in states)
    if not np.isfinite(flux):
        return float("inf")

    area = np.asarray(prob.area, dtype=np.float64)
    rid = np.asarray(prob.node_rid)
    row_ptr = np.asarray(prob.row_ptr)
    col_edge = np.asarray(prob.col_edge)

    #  the two elements each edge joins, read off the element-to-edge map
    ends: Dict[int, List[int]] = {}
    for n in range(prob.n_nodes):
        for k in range(int(row_ptr[n]), int(row_ptr[n + 1])):
            ends.setdefault(int(col_edge[k]), []).append(n)
    arcs = [(v[0], v[1], float(area[e] * flux)) for e, v in ends.items() if len(v) == 2 and area[e] > 0.0]
    feeds = [n for n in range(prob.n_nodes) if int(rid[n]) in (PT_INLET, MASS_FLOW_INLET)]
    outlets = [n for n in range(prob.n_nodes) if int(rid[n]) == P_OUTLET]
    if not arcs or not feeds or not outlets:
        return float("inf")
    bound = _accumulated_capacity(prob.n_nodes, arcs, feeds, outlets)
    return bound if np.isfinite(bound) and bound > 0.0 else float("inf")


def seed_carries_more_than_flow(prob) -> bool:
    """Whether the seed of this network carries more than a flow magnitude.

    A heat-release flame divides its prescribed power by the seeded mass flow, so a smaller seeded
    flow means a larger seeded enthalpy rise, and a reacting network's seed is mixed through the
    graph for the same reason.  Both start well from the compiled reference and take markedly more
    iterations from a smaller one, so the flow scale is left alone for them.
    """
    if int(prob.model_id) == EQ_KERNEL:
        return True
    return bool(np.any(np.asarray(prob.node_rid) == FLAME_HEAT_RELEASE))


def seed_mdot_scale(prob) -> float:
    """Flow scale for the mean-flow seed: the compiled reference, or less where an area limits it.

    Taking the smaller of the compiled reference and :func:`throughput_bound` leaves a network with
    a prescribed inflow and a friction-limited network exactly as they are, and shrinks only the
    ones whose flow is set by an area the reference never looked at.  The result is never below
    ``SHRINK_FLOOR`` times the reference.

    Examples
    --------
    >>> scale = seed_mdot_scale(prob)              # doctest: +SKIP
    >>> x0 = initial_guess(prob, mdot0=0.05 * scale)   # doctest: +SKIP
    """
    reference = float(prob.var_scale[0])
    if seed_carries_more_than_flow(prob):
        return reference
    return float(max(SHRINK_FLOOR * reference, min(reference, throughput_bound(prob))))
