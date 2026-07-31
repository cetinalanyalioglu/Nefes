# Compiled backends

The kernels have always been compiled at run time by numba.
That suits a desktop session, and suits neither of two other places the solver should run.
Browsers have no compiler to invoke, and a cold start pays the just-in-time pass before any answer appears.
This document describes how one set of kernel sources came to serve three backends: compiled at run time, compiled ahead of time, and interpreted.
Because the obvious routes to the second are wrong in instructive ways, it also records what was measured along the way.

## One source, three backends {#sec-backends-shape}

A kernel module is **plain Python**.
Nothing in a body names a backend, and the numba and interpreted paths read it exactly as written:

``` python
def smooth_step(x, delta):
    return 0.5 * (1.0 + x / ksqrt(x * x + delta * delta))
```

Everything that makes it C belongs in a counterpart declaration file, read only by the ahead-of-time build:

``` cython
cpdef prim_t smooth_step(prim_t x, prim_t delta) noexcept nogil
```

The type `prim_t` is generic over `double` and `double complex`, so one body yields the real specialization that evaluates the residual and the `complex128` one that carries the complex-step seed — the same pair numba produces, from the same source (see [derivatives](../theory/derivatives.qmd)).
The declarations are checked against the bodies when the build runs, so a signature that drifts from its function is a build error rather than a silent mismatch.

Two consequences are worth stating plainly.
A kernel body is never written twice, and no kernel module is aware that more than one backend exists.

## Where a routine is written twice {#sec-backends-primitives}

For one reason, and so far in one place: **numpy dispatches on the argument where C cannot**.
Three of them, `ksqrt`, `kexp` and `klog`, exist because C has no generic elementary functions.
`kreal` exists because the real part of a `double` is not spelled the same way as that of a `double complex`, and `kzeros` because the dtype of a new buffer cannot be chosen at run time in C.
A related reason accounts for `kview2` and `kview3`.
Reading a block of the packed thermochemistry bundle at its own shape is a reshape on an array, and is impossible on a typed buffer, which has no such method; compiled, the view is built from the block's address instead.
`_prim.py` holds the interpreted forms and `_prim.pxd` the compiled ones, each resolved per specialization.
That pair is the entire per-backend surface of the design.

The dtype-dispatched complex-step splices looked like a third such place, and mostly are not.
A splice that merely *adds* an imaginary response needs no test on its argument types at all.
Since $z - \Re(z)$ is $\mathrm{i}\,\Im(z)$, and is exactly zero for a real argument, one expression returns the bare real value on the residual path and the seeded value on the Jacobian path, at whatever dtype the arguments carry.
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
Writing the square root as `x ** 0.5` is the obvious way to stay generic without naming a C routine, and it is ten times slower.
The compiler emits a call to `pow`, which it may not fold to the hardware square-root instruction, because the two disagree on negative zero.
Naming the C routine recovers all of it.
The lesson generalizes — where a kernel is slower compiled than jitted, look first for an elementary function that has become a library call.

## Scratch buffers, and why the equilibrium engine is not simply mechanical {#sec-backends-scratch}

A kernel that allocates its own working arrays costs little under numba and a great deal compiled.
numba has its own allocator and reaches an array in tens of nanoseconds; the compiled kernels go back through numpy, which is an order of magnitude dearer:

| three scratch buffers, per call | |
|---|---|
| numba | 43 ns |
| compiled | 539 ns |
| buffers supplied by the caller | 0.6 ns |

For the smoothing and dense-solve kernels this does not arise -- they allocate nothing.
For the element-potential equilibrium it decides the port.
That solve takes about sixteen working arrays and converges in roughly two microseconds when warm, so allocation alone would exceed the arithmetic, and the compiled engine would end up slower than the jitted one.

The remedy is the same on every backend and helps numba too: fewer, larger buffers, and eventually none at all.
Consolidating the engine's working arrays took it from thirteen allocations per solve to four, which is what brought the compiled engine level with the jitted one and let it be compiled at all.

The last four are gone as well, and by the third route: the caller owns the space.
An assembly pass already allocates a per-edge cache to warm-start the equilibrium from, so the engine's working space is reserved on the end of the same row and the whole solve allocates nothing.
`equil_scratch_len` says how wide that is.
Each routine takes the region it needs and passes the rest to the routine below, and every one of them still allocates its own when handed a buffer too small.
That is what leaves the public `equilibrate_HP`, and the tests calling it, unchanged.

One buffer serves every dtype the solve wants.
A pivot vector is whole numbers, a phase-present flag is a byte, and the sound speed works at the dtype of the state, so `kviewi`, `kviewb` and `kscratch` read those regions off the same floats.
A complex value is two floats wide, so its region is reserved at twice the length, and the real case uses half.
Two places had to be cleared rather than merely written, being the two that read before writing.
A condensed species is never given a correction of its own, so the damping factor reads zeros there, and the condensed rows of the sensitivity right-hand side are zero by construction.
Handed a used buffer, both would otherwise read the last solve's numbers.

On the reacting 42-edge combustor this took the compiled build from 765 ms to 571 ms per solve, against 126 ms under numba.

## Routes that do not work {#sec-backends-rejected}

**Annotating the bodies instead of declaring them separately.**
Types can equally be given as decorators and annotations in the Python source.
That form is more expressive, since it can name a calling convention and branch on the specialization inside a body.
The two mechanisms are nonetheless mutually exclusive: a module cannot use both, and only the declaration file lets *other* compiled modules call in.
A kernel layer is a web of calls between modules, and a call that crosses back into Python costs 86 ns against 2.7 ns for the body, so the declaration file is the only viable choice.

**Letting a specialization test reach the bodies.**
A test such as `if prim_t is double` written inside a body is invisible to numba, which type-infers the whole function including branches it will never take and fails on a name that means nothing to it.
Keeping the bodies free of compiler names avoids this entirely.

**Slicing in the argument list of a generic kernel.**
`f(est[:, e])` does not compile where `f(col)` after `col = est[:, e]` does: a slice written at the call is not something the compiler will take a specialization from, and it reports only that no candidate matched.
Every such call site names its view first.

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

No part of the solver depends on it, because every call site already passes the state-derived argument first and the smoothing scale last, which is the natural order to write them in.
What does notice is a complex-step probe, which seeds one input at a time and leaves the others real.
Those promote every *state* argument before calling, with a zero imaginary part on the unseeded ones — precisely what numba was doing implicitly, so the derivative is unchanged and the probe reads the same on all three backends.
The promotion stops at the state: an element's own parameters are build-time constants that are real everywhere in the package, and a probe that promotes them too is asking for a specialization the solver never runs.

## Where a generic call has to be told which form to run {#sec-backends-untyped}

The choice above is made at the call, from the argument types the compiler can see — and there is one place where it can see none.
A handful of routines in a compiled module are deliberately left untyped, because they choose between kernels of different argument types and no single declaration can express that.
Their arguments are therefore plain Python objects, and a generic call made from one of them has nothing to choose from: the compiler picks the complex form, and a real state comes back complex.
Nothing raises, because complex arithmetic goes on working; the residual simply carries an imaginary part that means nothing.

Where such a call must stay generic it is made through a module-level name instead — a Python call, which chooses on the value rather than the declaration.
That costs about a microsecond and is paid once per edge recovery, against a recovery that is already several.
`test_a_real_state_stays_real_through_every_reacting_entry_point` steps the reacting entry points on real input and holds the property directly, since this is the one failure here that produces an answer rather than an error.

## Where the compiled backend stands {#sec-backends-standing}

A reacting mean-flow solve of the packaged 42-edge combustor case, whose Jacobian is two thirds of it:

| backend | solve | residual (all real) | Jacobian (complex-stepped) |
|---|---|---|---|
| numba | 126 ms | 1.74 ms | 6.79 ms |
| compiled | 539 ms | 6.44 ms | 33.8 ms |
| plain Python | 24.9 s | — | — |

So the compiled backend is about forty times the interpreted one and about four and a half times slower than the jitted one.
The arithmetic is not what separates them: the smoothing and dense-solve kernels, which allocate nothing, are bit-identical and equally fast.
What separates them is everything around the arithmetic, and three things have been found there.

**Allocation**, now removed: the equilibrium engine's working arrays are the caller's, per the section above, which took the solve from 765 ms to 571 ms.

**Calls that left the compiled world**, also removed.
A cross-module call resolves to a C function only where the calling module's declaration file `cimport`s it; without that it goes out through the module dictionary, boxing every memoryview on the way.
Three of the four calls the innermost reacting path makes — into the equilibrium solve, the sound speed and the frozen leg — were doing exactly that, and each is made once per edge per Newton step per complex-step column.
Declaring them is most of what the 765-to-571 was.
The habit to keep: a cross-module call that is not `cimport`ed is a Python call, and nothing says so at build time.

**Objects made per solve**, largely removed.
`_attach_equil_imag` chooses between returning a real state and a complex one, which no single declaration can express, so it is left untyped and runs with Python semantics.
It was asking whether its elemental vector was complex, which meant building an array from a buffer on every solve — real ones included, where the answer is always no.
The three state arguments cross together, which is what one fused parameter enforces and what the public entry point promotes to ensure, so two scalar type tests answer the same question without allocating: 571 ms to 538 ms.
Its per-species loop over the complex mole vector went the same way, into one vector operation.

## What the remaining gap is, and what it is not {#sec-backends-remaining}

Four and a half times is worth understanding rather than guessing at, and the guesses were wrong.
Each of these was measured, and each is recorded because ruling a cause out is worth as much as finding one.

**It is not the arithmetic.**
Timing a kernel from Python charges every call for handing its arguments across; sweeping the work per call separates the two, and the slope is what the maths costs.
For the species polynomial evaluator that slope is **4.6 ns per species compiled against 4.3 jitted** — parity.
The instruction mixes agree too: about twenty multiplies and twenty adds either way, both scalar, neither vectorized, neither using fused multiply-add.

**It is not division by constants.**
The evaluator divides by 3 and by 5, which a compiler may not fold without fast-math, and four `divsd` survive in the compiled body.
Replacing them with reciprocal multiplies removes three and is worth 8% of that one kernel — real, and nowhere near the gap.

**It is not passing memoryviews between kernels.**
A memoryview argument is a 208-byte structure passed by value, and the innermost evaluator takes six of them.
In isolation that costs 2.35 ns a call, which is what six plain pointers cost.

**It is the cost of a call, and it compounds with depth.**
Every layer of the reacting path, measured on the same warm state, one Python crossing included in each:

| | numba | compiled | ratio |
|---|---|---|---|
| `_product_blocks` | 1.01 µs | 1.28 µs | 1.3 |
| `species_thermo9` | 0.29 µs | 0.74 µs | 2.5 |
| `lu_solve_copy` | 0.31 µs | 0.81 µs | 2.6 |
| `equilibrate_hp`, one warm solve | 1.79 µs | 3.78 µs | 2.1 |
| `equilibrate_hp_cs`, its wrapper | 1.90 µs | 4.91 µs | 2.6 |
| the whole warm closure | 1.38 µs | 7.21 µs | 5.2 |

The ratio rising monotonically with how deep the call sits is the signature of a fixed cost per call rather than slow arithmetic: the closure is several layers deep and a reacting assembly evaluates it tens of thousands of times.
Crossing into a kernel *from Python* costs 708 ns compiled against 268 ns jitted, because a buffer must be acquired for each array argument.
That is why a small kernel timed from Python looks far worse than it is, and why the `cimport`s above mattered so much.

**And it is partly the instruction set, which is worth naming because the two compilers do not choose it the same way.**
numba compiles for the processor it finds -- `znver4` here, with AVX-512 and fused multiply-add.
The ahead-of-time build compiles for the `x86-64` baseline, because a wheel has to run wherever it is installed, and that baseline has neither.
Handing gcc the real target puts seven fused multiply-adds into the species evaluator and takes the reacting solve from 537 ms to 517 ms.
That is four percent, not a factor, which is the same answer the parity measurement gave: the arithmetic was never the problem.
`NEFES_ACCEL_MARCH` sets it, defaulting to the portable baseline, since a binary built this way crashes on a processor without the instructions rather than running slower.

**What the crossings actually cost, by how the callee is declared.**
The ratio climbing with depth was first read as inlining, on the grounds that each kernel module is its own shared object and no call between them can be folded away.
That reading was incomplete, and the correction matters because it points the work somewhere else entirely.
Three routines doing identical arithmetic, called the same number of times from compiled code, differing only in their declaration:

| the call | cost |
|---|---|
| declared, writing into space the caller owns | 2.3 ns |
| declared, handing a tuple back | 91 ns |
| **not declared, so the call enters Python** | **583 ns** |

A declared call is a C call and costs nothing worth naming.
Returning a tuple costs forty times that, because a real Python tuple is built and every value in it boxed: a float becomes an object, an array becomes a memoryview object.
Calling a routine the `.pxd` does not cover costs two hundred and fifty times as much, since every argument is boxed on the way in, and an array argument is the costly kind.

**The inner loop is not where most of the gap is, but it was not clean either.**
Timed over its iteration cap, where per-call cost amortizes away, one Newton iteration of `equilibrate_hp` was **324 ns jitted against 500 ns compiled -- 1.54x**.
That was first read as the floor, on the grounds that everything the loop calls is declared.
Reading the disassembly rather than the timings said otherwise.
The loop was fetching `RU`, `TOL`, `MAX_ITER`, `MOLE_FRAC_FLOOR` and `CONDENSED_INCLUDE_TOL` out of the module dictionary, boxing doubles to compare against them, and unboxing the answers.
That came to nine `PyFloat_FromDouble`, five `PyObject_RichCompare`, five `PyObject_IsTrue` and thirty-one deallocations per call.
`TRACE` and `LN_TRACE_CAP` were already C globals for exactly this reason; the rest had simply never been added.

Declaring them took the loop to **365 ns against 326 jitted -- 1.12x**, and `equilibrate_hp` from 4,718 machine instructions to 4,004 with none of those Python calls left in it.
So the arithmetic core is at parity, as the per-species measurement always said it was, and the whole of the remaining gap is in the layers around it.

A lesson worth keeping: a timing decomposition says how much, and only the generated code says what.
Three attributions were made from timings alone here and two of them were wrong.

Named so far, per closure call:

- `_attach_equil_imag` is deliberately absent from the `.pxd` -- it asks what type its arguments are, which no declaration can express -- so its call boxes seven arrays and enters Python: **~580 ns**, the largest single item found.
- Four or five tuple returns in the chain, at ~91 ns each: **~400 ns**.
- The bundle accessors return several memoryviews at once, each of which becomes an object.
- The warm closure still allocates its elemental vector and its composition guess through `kzeros`, at roughly 180 ns each compiled against 14 ns jitted.

So the direction is fewer and less costly crossings rather than faster maths, and 1.54x is the floor those changes approach rather than parity.
One crossing was removed while measuring.
The solve handed its moles back through `np.asarray`, which compiled is a module-global lookup, an attribute lookup and a call into numpy on the way out of every solve.
That is a tenth of the closure, and it moved to the one public caller that wants an array.

**How the splice was made declarable.**
Its caller is fused on `prim_t`, and the branch it exists to make is a genuine one on dtype: the real path must skip the sensitivity solve, the complex path must run it.
Expressing that without a runtime type test needs a compile-time fused branch (`if prim_t is double:`), which the shared body cannot carry -- the same source feeds numba and the interpreter, and neither knows what that means.

The question moved into `_prim` instead, which is where the allowance to write a routine twice belongs, and it exists for exactly this reason.
`kiscomplex` asks which of the two solves this is, `kimag` reads a seed off a value, and `kcomplex` puts one back.
Each is three lines, each is answered by the compiler in a compiled build and by the value in an interpreted one, and between them the splice becomes an ordinary declared routine writing into space the caller owns.
The kernels above it are unchanged, which is the property that mattered.

What it bought, measured before and against after on the same machine:

| | before | after |
|---|---|---|
| warm closure, complex step | 11.50 µs | 8.07 µs |
| warm closure, real | 6.06 µs | 6.04 µs |
| a 15-element reacting solve | 27.6 ms | 25.4 ms |
| that solve against numba | 3.54 | 3.39 |

The complex-step path is where it lands, and that is the one a solve spends its time in: a Jacobian is built by complex step, so each real residual is followed by a column per unknown.
The real path barely moves, because what the call cost it got back it spends again on the two buffer views and the copy that replace the tuple -- worth knowing before assuming the same change pays everywhere.

Eight percent end to end, against thirteen predicted for this item.

Together with the constants above, a 15-element reacting solve went 27.6 -> 23.3 ms and the ratio 3.54 -> 3.07.
What is left is the crossings between the closure and the solve.
Those are the tuple returns still in the chain, the bundle accessors handing back several memoryviews at once, and the memoryview reference counting that survives everywhere, at thirty-one clears and fourteen increments in `equilibrate_hp` alone.

`auto` prefers numba where numba is installed, which is every desktop session; the compiled backend is what a browser build has instead of nothing.

## Coverage within a module, not merely of it {#sec-backends-coverage}

`backend_report()` counts modules, and a module reported as compiled can still hold a function the declarations do not cover.
Cython gives that one a Python signature -- every argument boxed on the way in, an array argument the costly kind -- and nothing anywhere says so.
That is how the equilibrium splice came to cost 583 ns a call against 2.3 for a declared one, while the report read ten of ten and was not wrong.

So a kernel function must be either declared or explained, and `tests/test_backend_coverage.py` holds it:

- every module-level function in a kernel body is named in its counterpart `.pxd`, as a declaration or in a comment saying why not;
- the routines of the reacting hot chain are named individually, since an undeclared one there is a mistake rather than a judgement;
- the engine's constants are C globals, since each one left Python is a dictionary lookup per use.

Naming the reason in the `.pxd` rather than in a list beside the test is deliberate: it keeps the account next to the declarations it is about, where the next person to add one will be reading.

## What a compiled kernel does besides arithmetic {#sec-backends-crossings}

Declaring a function is not the end of it.
A declared body still crosses into Python whenever it reaches a name the declarations do not cover, fetches a constant from the module dictionary, or hands a value back as an object, and none of that is reported anywhere.

Reading the generated C for every kernel found three hundred and thirty-three such operations, most of them on paths a solve takes for every edge:

- the equilibrium engine's constants, `RU` among them, fetched from the dictionary per use;
- the kinetic-energy root's control constants, fetched inside a bracket-and-bisect loop;
- the gas-model ids, so that each per-edge dispatch boxed an integer and compared two objects, four times over to reach the last branch;
- the scratch sizers, declared but never cimported, so each call boxed three integers and went out by name;
- three layers of the kinetic-energy path left undeclared alongside the one dispatcher that needs to be;
- the edge-state slot indices, declared as C constants where they are defined and not where the residual sweep reads them, so `est[ES_MDOT, e]` was a dictionary lookup for every edge of every scalar;
- `for nd in (nt, nh)`, which builds a tuple of two boxed integers each time round, inside the Jacobian's column sweep.

None remain.
The last of them appeared to be a lower bound, and was not.
`equilibrate_tp` reported `(ntot, flag, nit)` to a caller in Python, and a compiled function that reports three values to Python does have to build a tuple, though only if it is the one reporting.
It writes into space the caller owns, and `nefes.thermo.equilibrate`, which is ordinary Python, makes the tuple there.
The two bundle accessors went the same way, to `nefes.chem.chemistry`, where reshaping an array is free.

That is the general shape of it, and it is worth stating plainly because it was the thing repeatedly mistaken for a limit: **a kernel never needs a Python object.**
The boundary is real but it is not inside the kernel -- it is in the module that calls it, which is Python already and pays nothing to be.

Everything else went, and most of it was structural rather than accidental.
The producers of a state -- the equilibrium solve, the frozen leg, the kinetic-energy root and the closures over them -- all returned `(T, rho, c, W)` or similar as a tuple, once per edge per residual evaluation.
They write into space their caller owns instead.
The per-edge row carries three slots in its tail, one for the result, one for a blended leg, and one for the inner evaluations of the root.
Each slot is eight values wide: four for the state, and four for the routines below it, which hand theirs back the same way.
The dispatcher said to be irreducible was not: `kiscomplex` answers its question at compile time, once `kcomplex` and `kimag` replaced the complex literals that could not be written generically.

What this is worth is smaller than the count suggests, and the reason is worth stating: **a count says what the compiler emitted, not what the processor runs**.
Some of the three hundred sat on branches a warm solve never takes.
The per-iteration constants were worth 1.54x to 1.12x on the Newton loop; the rest of it moved a fifteen-element reacting solve from 23.1 ms to 22.2, against 7.3 under numba.

`tests/test_backend_coverage.py` holds the routines that may do none of it, by reading the same generated C.
That is the part meant to last: everything above was found by looking once, and without a test the next one goes unnoticed exactly as these did.

**Where `nogil` can be had it is worth more than any of that.**
A routine declared so cannot contain a Python operation, because the compiler refuses to build one that does -- it fails at the build, not in a test, and it holds for code nobody thought to list.
The per-node kernels of the residual sweep were declared `except *`, which both permitted Python inside them and made every call to them carry an error check.
Declaring them `noexcept nogil` removed the checks and immediately refused to compile: `est[ES_AREA, e].real`, an attribute access on a value whose type is generic, once per element, where `kreal` is the spelling that resolves at compile time.
That is the mechanism to reach for first; the generated-C check is for the layers that must keep the GIL because they allocate or return objects.

Which layers those are is not a judgement call, and the compiler settles it: `_ke_secant`, `recover_edge`, `recover_all` and `pg_solve_density` were each tried and each refused, because every one of them reaches a routine that returns a tuple or raises.
A tuple is a Python object and a raise needs somewhere to put the exception, so the GIL has to be held for both.
That is the boundary in the current shape of the code, and moving it means removing tuple returns from the layers rather than arguing about the declaration.

## Selecting and building {#sec-backends-building}

`NEFES_BACKEND` selects the backend and `nefes.backend()` reports it; naming one that is not installed is an error rather than an unreported fallback, so a run never quietly loses the speed it asked for.
The ahead-of-time build is opt-in and needs a C compiler:

``` bash
NEFES_BUILD_ACCEL=1 pip install -e .[accel]
```

Compiled modules land in `nefes/_accel`, mirroring the package layout, rather than beside their sources.
Keeping them apart is what lets one checkout run any backend, so the three can be compared against each other — which is how their agreement is checked at all.
`auto` prefers numba where it is installed, for the reason measured above.

## Installing where there is no compiler {#sec-backends-browser}

A browser session installs the package as a wheel, into an interpreter that cannot build anything and has no numba to build with.
Two properties of the install have to hold for that to work, and both are the kind that fail silently.

**The caller must not ask for numba.**
It has no WebAssembly build, so a resolver that sees it as a hard requirement fails before it ever looks at Nefes.
It is therefore requested only off that platform:

``` toml
"numba>=0.60; sys_platform != 'emscripten'",
```

Nothing changes for any other install — the marker is true everywhere else — and the backend seam already treats numba as something to look for rather than something to assume.

**A tree of kernel sources is not a build.**
The build copies each kernel source into `nefes/_accel` and *then* compiles it, so the tree exists well before anything in it can run, and a wheel built without a compiler carries the copies and none of the results.
What the backend looks for is therefore a built extension rather than the directory that holds one.
Otherwise such an install announces the compiled backend and runs every kernel as plain Python, which is the shortfall this design is otherwise careful to report.

There is one failure that only a bare install produces.
The redirect that points a kernel's import name at its compiled twin is placed ahead of the ordinary import path, so it is consulted about every module the session loads.
That includes any module it imports itself, which is then asked back through it.
`importlib.util` was imported inside it, and a desktop session never noticed, because numba imports that module long before.
Where numba is absent nothing does, and the session ends in unbounded recursion rather than in an error that names the cause.
The hook now imports nothing at all.

## The order the port has to go in {#sec-backends-order}

A compiled kernel and a jitted one cannot share an array between them.
The compiled side holds a typed buffer, and handing that to a numba function passes a memoryview object rather than the array numba expects, which it refuses to type.
Declaring the parameter untyped avoids it, at the cost of the typing that made compiling the module worthwhile.

So a module can be compiled once every kernel it calls has been, and not before — which fixes the order, bottom-up along the call graph:

| | module | calls |
|---|---|---|
| done | `assembly._prim` | — (a header when compiled) |
| done | `assembly.smooth`, `assembly.dense` | the primitives |
| done | `thermo.perfect_gas` | the primitives |
| done | `assembly.closure` | `thermo.perfect_gas` |
| done | `thermo.kernel` | `assembly.dense`, the primitives |
| done | `thermo.edge_state` | `thermo.kernel`, `assembly.smooth` |
| done | `thermo.api` | `thermo.edge_state`, `thermo.perfect_gas` |
| done | `elements.kernels` | `assembly.smooth` |
| done | `assembly.recover` | `thermo.api`, `assembly.closure` |
| done | `assembly.assemble` | `assembly.recover`, `elements.kernels` |

Compiling one out of turn does not merely lose speed; it stops the call working at all.

## Knowing what is compiled {#sec-backends-coverage}

That fallback is the one failure in this design that would otherwise look like success.
Under the ahead-of-time backend there is no run-time compiler to detect a module that was not built; it simply runs interpreted, and a solve that has become a hundred times slower still returns the right answer.
The runtime therefore reports coverage rather than assuming it.

`nefes.backend_report()` names the active backend and every kernel module running interpreted under it, and a session that selects the compiled backend with an incomplete build says so on import rather than waiting to be profiled:

```
backend            : accel
kernel modules     : 3/10 compiled

running as plain Python, orders of magnitude slower than either compiler:
    nefes.thermo.kernel
    ...
```

One inventory in `nefes/_backend/_kernel_modules.py` is what both the build and the report read, and a module is ported precisely when a declaration file appears beside it — so the build list is derived rather than repeated, and the two cannot drift.
A test steps the package for modules that apply the backend's decoration and fails if the inventory has fallen behind them.
