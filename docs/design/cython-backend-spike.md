# Cython backend spike -- measured findings (assembly/smooth.py primitives)

All timings: 2,000,000 iterations of smooth_step, gcc 13.3 -O3, one core.

| build                                          | real      | complex   |
|------------------------------------------------|-----------|-----------|
| numba (today)                                   |  2.67 ns  | 11.35 ns  |
| Cython, cdef inline + fused + libc sqrt/csqrt   |  2.71 ns  | 13.35 ns  |
| Cython, augmenting .pxd only (`** 0.5`)         | 25.78 ns  | 27.51 ns  |
| plain Python                                    | 233.45 ns | --        |

Values bit-identical to numba in every compiled case (0.0e+00 difference).
Complex step through the compiled code matches the analytic derivative to 6.9e-12.

## What works
- An augmenting `.pxd` **can** carry `ctypedef fused` and `@cython.locals`, so locals
  can be typed without touching the `.py`.
- numba folds `if cython.compiled:` as a compile-time constant.
- `@overload` on a primitive hides a Cython-only fused branch from numba's type
  inference entirely -- numba never sees `real_t`.

## What does not
- `cdef inline` is rejected in an augmenting `.pxd` ("Declarations should not be
  declared inline"), and without inlining plus a real `sqrt` the gap to numba is ~10x.
- `from X import name` in the `.py` plus `from X cimport name` in the `.pxd` is
  rejected: "Assignment to non-lvalue". So a C primitive cannot shadow a Python import,
  which rules out keeping the `.py` free of Cython names.
- A fused-type branch (`if real_t is cython.double`) in a body numba must compile fails
  type inference -- unless that body is replaced by `@overload`.
- `-ffast-math` must never be enabled: flush-to-zero would destroy the 1e-30 imaginary
  part the complex step depends on.

## Conclusion
Reaching numba parity requires Cython-aware source: `cdef inline`, fused-type branching
and libc cimports. Pure-Python mode expresses all three, so one source can still serve
all three backends -- at the cost of `import cython` resolving at run time.
