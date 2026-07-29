# Kernel architecture

At the core of the framework is a small set of compiled *kernels*, plain typed functions that evaluate element residuals and their derivative seeds.
They stand in place of a hierarchy of element objects with virtual methods.
This document explains that choice and its mechanics: how an element is identified by an integer, and how one source compiles to both a real-valued and a complex-valued specialization.
Behind the arrangement is the *kernels over objects* principle of [the design philosophy](philosophy.md).
The numerics belong to kernels that never import the object shell, and the shell never enters the inner loop.
@fig-architecture shows the split.

![The object shell assembles a network and freezes it into an immutable compiled problem, which the compiled kernel consumes to return the residual $R$ and Jacobian $J$; the shell's sparse solve and perturbation analyses drive that exchange.](figures/nefes_arch.svg){#fig-architecture}

## Why kernels, not objects {#sec-kernels-why}

An object-oriented element hierarchy is perhaps the most tempting design, with a base class carrying a virtual `residual` method overridden per element type.
It is the wrong one for this inner loop.
Within each Newton iteration the residual and Jacobian are evaluated thousands of times over every edge of the network.
The inner loop must therefore be a flat sweep over typed arrays that reads well from cache, not a walk over a tree of objects dispatching through virtual tables.
Objects are accordingly confined to the outside of the system.
An object shell builds the network, names elements, and presents results, while the state sits on the edges as plain arrays and the equations in compiled kernel functions.
The shell owns no numerics and the kernels import no shell, so the two evolve independently and the hot path stays free of allocation and indirection.

## Integer dispatch on a residual identifier {#sec-kernels-dispatch}

Each element type is assigned a small integer *residual identifier*, and the residual kernel dispatches on it rather than on an object's type.
The identifiers are a flat list: an isentropic area change, a loss, a wall, a heat-release flame, a cavity, a transfer-matrix element, and so on.
A companion table maps each back to a readable name for diagnostics.
An element additionally carries an *acoustic identifier*, which selects how it contributes to the perturbation operator.
The default contributes only through the inherited linearization, whereas a duct contributes a propagation-phase stamp, and a cavity a finite-volume storage stamp (see [assembly](assembly.md#sec-assembly-stamps)).
Dispatching on an integer keeps the kernel a single compiled function with a branch on a *type tag*.
That tag is constant across the flow state, and therefore admissible where a branch on the flow state itself is not, so the compiler can specialize the function and the inner loop pays no virtual-call cost.
Adding an element type is thus adding an identifier, a residual branch, and a catalogue constructor, with no change to the assembly, the solver, or the derivative engine.

## Dtype-generic dual compilation {#sec-kernels-dual-compilation}

The single most important property of a kernel is that it is written *once* but compiled *twice*, from the same source, in two numeric types.
In the `float64` specialization it evaluates the real-valued residual that the Newton iteration drives to zero.
In the `complex128` specialization it evaluates the same expression on a complex-stepped input, to carry the derivative seed (see [the complex-step derivative](complex-step.qmd)).
Because both specializations are generated from one function body, a change to a residual automatically changes its derivative.
There is no separate Jacobian code to keep in step, which is precisely how the exact derivatives are obtained at no extra cost.
Dual compilation is therefore what joins the *kernels over objects* and *exact derivatives* principles.
The kernel form makes the dtype-generic construction possible, and that construction makes the complex-step Jacobian inexpensive.
It also imposes the analyticity discipline structurally.
An operation not defined identically on the real and complex specializations, such as a branch on the sign of the argument, would compile to two different functions and destroy the correspondence.
That is the deeper reason the residuals must avoid such branches.

These kernel outputs are wired into the assembled residual vector and sparse Jacobian, and the same kernels are reused to stamp the acoustic operator (see [assembly](assembly.md)).
