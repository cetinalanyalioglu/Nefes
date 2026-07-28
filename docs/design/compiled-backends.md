# Compiled backends

The kernels have always been compiled at run time by numba.
That is a good fit for a desktop session and no fit at all for two other places the solver should run: a browser, where there is no compiler to invoke, and a cold start, where the just-in-time pass is paid before any answer appears.
This document describes how one set of kernel sources came to serve three backends — compiled at run time, compiled ahead of time, and interpreted — and, because the obvious routes to the second are wrong in instructive ways, what was measured along the way.

## One source, three backends {#sec-backends-shape}

A kernel module is **plain Python**.
Nothing in a body names a backend, and the numba and interpreted paths read it exactly as written:

``` python
def smooth_step(x, delta):
    return 0.5 * (1.0 + x / ksqrt(x * x + delta * delta))
```

Everything that makes it C lives in a sibling declaration file, read only by the ahead-of-time build:

``` cython
cpdef prim_t smooth_step(prim_t x, prim_t delta) noexcept nogil
```

The type `prim_t` is generic over `double` and `double complex`, so one body yields the real specialization that evaluates the residual and the `complex128` one that carries the complex-step seed — the same pair numba produces, from the same source (see [complex-step](complex-step.qmd)).
The declarations are checked against the bodies when the build runs, so a signature that drifts from its function is a build error rather than a silent mismatch.

Two consequences are worth stating plainly.
A kernel body is never written twice, and no kernel module is aware that more than one backend exists.

## Where a routine is written twice {#sec-backends-primitives}

For one reason, and so far in two places: **numpy dispatches on the argument where C cannot**.
`ksqrt` exists because C has no generic square root; `kreal` because the real part of a `double` is not spelled the same way as that of a `double complex`.
`_prim.py` holds the interpreted forms and `_prim.pxd` the compiled ones, each resolved per specialization.
That pair is the entire per-backend surface of the design, and `exp` and `log` are expected to join it with the thermochemistry.

The dtype-dispatched complex-step splices looked like a third such place, and mostly are not.
A splice that merely *adds* an imaginary response needs no test on its argument types at all: since $z - \Re(z)$ is $\mathrm{i}\,\Im(z)$ and is exactly zero for a real argument, one expression returns the bare real value on the residual path and the seeded value on the Jacobian path, at whatever dtype the arguments carry.
Two of the four splices were rewritten this way and lost their numba specializations entirely.
The two that remain do not yield to it: one returns an array whose dtype must follow the seed, and the other runs a different algorithm on the seeded path rather than adding a term to the same one.

## What was measured {#sec-backends-measured}

Timings are two million evaluations of `smooth_step`, gcc 13.3 at `-O3`, one core.
Every compiled result below is bit-identical to numba, and a complex step taken through the compiled code matches the analytic derivative to seven parts in $10^{12}$.

| build | real | complex |
|---|---|---|
| numba | 2.67 ns | 11.35 ns |
| compiled, square root cimported from `_prim.pxd` | 2.70 ns | 13.68 ns |
| compiled, square root written as `** 0.5` | 25.78 ns | 27.51 ns |
| plain Python | 233 ns | — |

The third row is the instructive one.
Writing the square root as `x ** 0.5` is the obvious way to stay generic without naming a C routine, and it costs a factor of ten: the compiler emits a call to `pow`, which it may not fold to the hardware square-root instruction because the two disagree on negative zero.
Naming the C routine recovers all of it.
The lesson generalizes — where a kernel is slower compiled than jitted, look first for an elementary function that has become a library call.

## Scratch buffers, and why the equilibrium engine is not simply mechanical {#sec-backends-scratch}

A kernel that allocates its own working arrays is cheap under numba and is not cheap compiled.
numba has its own allocator and reaches an array in tens of nanoseconds; the compiled kernels go back through numpy, which is an order of magnitude dearer:

| three scratch buffers, per call | |
|---|---|
| numba | 43 ns |
| compiled | 539 ns |
| buffers supplied by the caller | 0.6 ns |

For the smoothing and dense-solve kernels this does not arise -- they allocate nothing.
For the element-potential equilibrium it decides the port: that solve takes about sixteen working arrays and converges in roughly two microseconds when warm, so allocation alone would come to more than the arithmetic and the compiled engine would land slower than the jitted one.

The remedy is the same on every backend and helps numba too: the working arrays are handed in rather than made, once per solve instead of once per call.
Until that is done the equilibrium engine stays uncompiled, and the coverage report says so.

## Routes that do not work {#sec-backends-rejected}

**Annotating the bodies instead of declaring them separately.**
Types can equally be given as decorators and annotations in the Python source.
That form is more expressive — it can name a calling convention and branch on the specialization inside a body — but the two mechanisms are mutually exclusive: a module cannot use both, and only the declaration file lets *other* compiled modules call in.
A kernel layer is a web of calls between modules, and a call that crosses back into Python costs 86 ns against 2.7 ns for the body, so the declaration file is the only viable choice.

**Letting a specialization test reach the bodies.**
A test such as `if prim_t is double` written inside a body is invisible to numba, which type-infers the whole function including branches it will never take and fails on a name that means nothing to it.
Keeping the bodies free of compiler names avoids this entirely.

**Claiming contiguity that the caller does not have.**
A declaration such as `prim_t[::1]` promises a contiguous buffer and is rejected at the boundary when one does not arrive.
Several kernels take a composition vector that reaches them as a *column* of the two-dimensional solve state, whose entries are a row apart; those must be declared strided.
numba accepts either without being told, so this is a class of mistake that only the compiled build finds — and it finds it loudly, at the call rather than in the answer.

**Enabling fast-math.**
`-ffast-math` implies flush-to-zero, which would erase the $10^{-30}$ imaginary part the complex-step Jacobian is carried in.
It must never be added to these modules, however inviting the arithmetic looks.

## The one difference between the backends {#sec-backends-promotion}

Numba promotes: given a call whose arguments mix real and complex, it unifies them and compiles the wider specialization.
The ahead-of-time compiler chooses a specialization from the first argument instead and then coerces the rest, so widening a later real argument is fine and narrowing a later complex one is refused.

Nothing in the solver notices, because every call site already passes the state-derived argument first and the smoothing scale last, which is the natural order to write them in.
What does notice is a complex-step probe, which seeds one input at a time and leaves the others real.
Those promote every argument before calling, with a zero imaginary part on the unseeded ones — precisely what numba was doing implicitly, so the derivative is unchanged and the probe reads the same on all three backends.

## Selecting and building {#sec-backends-building}

`NEFES_BACKEND` selects the backend and `nefes.backend()` reports it; naming one that is not installed is an error rather than a silent downgrade, so a run never quietly loses the speed it asked for.
The ahead-of-time build is opt-in and needs a C compiler:

``` bash
NEFES_BUILD_ACCEL=1 pip install -e .[accel]
```

Compiled modules land in `nefes/_accel`, mirroring the package layout, rather than beside their sources.
Keeping them apart is what lets one checkout run any backend, so the three can be compared against each other — which is how their agreement is checked at all.
While the build covers only part of the kernel layer, `auto` prefers numba: anything uncompiled falls back to plain Python, so a partial build is slower than numba rather than faster.

## The order the port has to go in {#sec-backends-order}

A compiled kernel and a jitted one cannot share an array between them.
The compiled side holds a typed buffer, and handing that to a numba function passes a memoryview object rather than the array numba expects, which it refuses to type.
Declaring the parameter untyped avoids it, at the cost of the typing that made compiling the module worth it.

So a module can be compiled once every kernel it calls has been, and not before — which fixes the order, bottom-up along the call graph:

| | module | calls |
|---|---|---|
| done | `assembly._prim` | — (a header when compiled) |
| done | `assembly.smooth`, `assembly.dense` | the primitives |
| done | `thermo.perfect_gas` | the primitives |
| done | `assembly.closure` | `thermo.perfect_gas` |
| next | `thermo.kernel` | `assembly.dense`, the primitives |
| | `thermo.edge_state` | `thermo.kernel`, `assembly.smooth` |
| | `thermo.api` | `thermo.edge_state`, `thermo.perfect_gas` |
| | `assembly.recover` | `thermo.api`, `assembly.closure` |
| | `elements.kernels` | `assembly.smooth` |
| | `assembly.assemble` | `assembly.recover`, `elements.kernels` |

Every remaining module is therefore gated on the equilibrium engine, and the engine is gated on its working arrays (see above).
Compiling one out of turn does not merely lose speed; it stops the call working at all.

## Knowing what is compiled {#sec-backends-coverage}

That fallback is the one failure in this design that would otherwise look like success.
Under the ahead-of-time backend there is no run-time compiler to catch a module that was not built; it simply runs interpreted, and a solve that has become a hundred times slower still returns the right answer.
So coverage is reported rather than assumed.

`nefes.backend_report()` names the active backend and every kernel module running interpreted under it, and a session that selects the compiled backend with an incomplete build says so on import rather than waiting to be profiled:

```
backend            : accel
kernel modules     : 3/10 compiled

running as plain Python, orders of magnitude slower than either compiler:
    nefes.thermo.kernel
    ...
```

One inventory in `nefes/_backend/_kernel_modules.py` is what both the build and the report read, and a module is ported precisely when a declaration file appears beside it — so the build list is derived rather than repeated, and the two cannot drift.
A test walks the package for modules that apply the backend's decoration and fails if the inventory has fallen behind them.
