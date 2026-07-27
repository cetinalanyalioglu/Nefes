"""Timing harness for the reacting mean-flow hot path.

Reports where a reacting solve spends its time, at three levels of detail:

* the whole solve, and the residual / Jacobian assembly passes that dominate it;
* one edge-state recovery, split into the outer kinetic-energy density root and
  the inner equilibrium closure it calls repeatedly;
* the equilibrium solve on its own, cold and warm-started.

Run it before and after a change to the assembly or thermochemistry kernels and
compare the two reports; ``--json`` writes the same numbers in machine-readable
form so two runs can be differenced.

Examples
--------
Time the packaged combustor case::

    python benchmarks/reacting_hot_path.py

Time another case and save the numbers::

    python benchmarks/reacting_hot_path.py --case my_case.yaml --json before.json

Notes
-----
The first solve of a session compiles the kernels, which dwarfs the solve; every
figure here is measured on a warmed-up second call.
"""

import argparse
import json
import os
import time

import numpy as np

from nefes.assembly.assemble import _warm_cache, jacobian, residual
from nefes.assembly.recover import ES_RHO, NS_EST, recover_edge
from nefes.io import load_case
from nefes.solver.control import EPS_FB, _stage_eps
from nefes.thermo.api import PERFECT_GAS
from nefes.thermo.edge_state import _ke_inner_state, _ke_root_real

DEFAULT_CASE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "examples",
    "combustion",
    "rql_combustor.yaml",
)
# Repeat counts per timed quantity, chosen so each measurement runs for a few
# milliseconds at least: the cheaper the call, the more repeats it needs.
N_SOLVE = 3
N_ASSEMBLY = 10
N_EDGE = 100


def _time(fn, repeats, *args):
    """Mean wall time [s] of ``fn(*args)``, after one warm-up call."""
    fn(*args)
    t0 = time.perf_counter()
    for _ in range(repeats):
        fn(*args)
    return (time.perf_counter() - t0) / repeats


def measure(case_path):
    """Time the hot path on one case and return the readings as a dict.

    Parameters
    ----------
    case_path : str
        Path to a YAML case.

    Returns
    -------
    dict
        Timings in seconds, plus the network sizes they should be read against.
    """
    net = load_case(case_path)
    net.solve()  # absorb the one-off kernel compilation
    t0 = time.perf_counter()
    sol = net.solve()
    t_solve = time.perf_counter() - t0

    prob, res = sol.problem, sol.result
    x = np.ascontiguousarray(res.x)
    eps = _stage_eps(float(np.max(np.abs(x[0]))) or 1.0, 0.0)

    out = {
        "case": os.path.basename(case_path),
        "n_edges": int(prob.n_edges),
        "n_nodes": int(prob.n_nodes),
        "n_solve": int(prob.n_solve),
        "n_elem": int(prob.n_elem),
        "nnz": int(len(prob.indices)),
        "iterations": int(res.iterations),
        "converged": bool(res.converged),
        "t_solve": t_solve,
        "t_residual": _time(residual, N_ASSEMBLY, prob, x, eps, EPS_FB, 0.0),
        "t_jacobian": _time(jacobian, N_ASSEMBLY, prob, x, eps, EPS_FB, 0.0),
    }

    # Per-edge breakdown on the busiest edge.  The kinetic-energy root and the inner
    # closure are reacting-only; a perfect-gas network has neither.
    reacting = [e for e in range(prob.n_edges) if int(prob.edge_model[e]) != PERFECT_GAS]
    if reacting:
        e = max(reacting, key=lambda i: abs(x[0, i]))
        xi = np.ascontiguousarray(x[3 : 3 + prob.n_elem, e])
        mdot, p, ht = float(x[0, e]), float(x[1, e]), float(x[2, e])
        area = float(prob.area[e])
        # The same cache layout the Jacobian assembly hands the kernels, so the per-edge
        # figures below are measured on the warm-started path the solver actually walks.
        cache = _warm_cache(prob)[e]
        est = np.zeros(NS_EST)
        recover_edge(int(prob.edge_model[e]), prob.tf, prob.ti, mdot, p, ht, area, xi, 0.0, est, cache)
        out["probe_edge"] = e
        out["t_recover_edge"] = _time(
            recover_edge, N_EDGE, int(prob.edge_model[e]), prob.tf, prob.ti, mdot, p, ht, area, xi, 0.0, est, cache
        )
        out["t_ke_root"] = _time(_ke_root_real, N_EDGE, 0, prob.tf, prob.ti, xi, mdot, p, ht, area, cache)
        # An empty cache is what the residual pass hands the kernels: no warm start at all.
        out["t_ke_root_cold"] = _time(_ke_root_real, N_EDGE, 0, prob.tf, prob.ti, xi, mdot, p, ht, area, np.zeros(0))
        out["t_inner"] = _time(_ke_inner_state, N_EDGE * 2, 0, prob.tf, prob.ti, xi, float(est[ES_RHO]), p, cache)
    return out


def report(m):
    """Print one measurement dict as a human-readable table."""
    print(f"case            : {m['case']}")
    print(
        f"network         : {m['n_edges']} edges, {m['n_nodes']} nodes, "
        f"{m['n_solve']} unknowns/edge, {m['n_elem']} elemental scalars, nnz(J) = {m['nnz']}"
    )
    print(f"solve           : {m['t_solve']*1e3:9.1f} ms   ({m['iterations']} iterations, converged={m['converged']})")
    print(f"  residual pass : {m['t_residual']*1e3:9.3f} ms")
    print(
        f"  jacobian pass : {m['t_jacobian']*1e3:9.3f} ms"
        f"   ({m['t_jacobian']*m['iterations']/m['t_solve']*100:.0f}% of the solve)"
    )
    ncol = m["n_solve"] * m["n_edges"]
    print(f"  per column    : {m['t_jacobian']/ncol*1e6:9.2f} us   ({ncol} columns)")
    if "t_recover_edge" in m:
        print(f"\nedge {m['probe_edge']} (reacting):")
        print(f"  recover_edge  : {m['t_recover_edge']*1e6:9.2f} us")
        print(
            f"  ke root warm  : {m['t_ke_root']*1e6:9.2f} us"
            f"   ({m['t_ke_root']/m['t_recover_edge']*100:3.0f}% of it,"
            f" ~{m['t_ke_root']/m['t_inner']:.1f} inner solves)"
        )
        print(
            f"  ke root cold  : {m['t_ke_root_cold']*1e6:9.2f} us"
            f"   (~{m['t_ke_root_cold']/m['t_inner']:.1f} inner solves)"
        )
        print(f"  inner closure : {m['t_inner']*1e6:9.2f} us")


def compare(before, after):
    """Print the speedup of ``after`` over ``before`` for every shared timing."""
    print(f"\n{'quantity':<16} {'before':>12} {'after':>12} {'speedup':>9}")
    for key in ("t_solve", "t_residual", "t_jacobian", "t_recover_edge", "t_ke_root", "t_ke_root_cold", "t_inner"):
        if key in before and key in after:
            b, a = before[key], after[key]
            print(f"{key:<16} {b*1e3:10.3f} ms {a*1e3:10.3f} ms {b/a:8.2f}x")


def main():
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--case", default=DEFAULT_CASE, help="YAML case to time (default: the packaged RQL combustor)")
    ap.add_argument("--json", default=None, help="write the readings to this path")
    ap.add_argument("--baseline", default=None, help="a previous --json file to compare against")
    args = ap.parse_args()

    m = measure(args.case)
    report(m)
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(m, fh, indent=2)
        print(f"\nwrote {args.json}")
    if args.baseline:
        with open(args.baseline) as fh:
            compare(json.load(fh), m)


if __name__ == "__main__":
    main()
