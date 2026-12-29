# Internals

The symbols documented on this page are **internal** to `PowerMatricesCore` and are
not part of the public API. They are documented here so that the published manual covers
every docstring shipped with the package, but they may change at any time without notice
and should not be relied on by downstream packages.

## Backend queries and half solves

These names of `PowerMatricesCore` are internal. `PowerNetworkMatrices` does not export them.

```@autodocs
Modules = [PowerMatricesCore]
Filter = t -> t in (
    PowerMatricesCore.is_available,
    PowerMatricesCore.supports_concurrent_use,
    PowerMatricesCore.HalfSolves,
    PowerMatricesCore.HalfAccumulator,
    PowerMatricesCore.supports_half_solves,
    PowerMatricesCore.half_solve_blocks,
    PowerMatricesCore.half_solve_order,
    PowerMatricesCore.left_solve!,
    PowerMatricesCore.right_solve!,
    PowerMatricesCore.reload!,
)
```

## `KLUWrapper`

`PowerMatricesCore.KLUWrapper` is a thin, allocation-aware wrapper over `libklu`
(provided by `SuiteSparse_jll`) used internally for sparse linear solves. None of these
symbols are exported from `PowerMatricesCore`.

```@autodocs
Modules = [PowerMatricesCore.KLUWrapper]
```

## `AccelerateWrapper`

`PowerMatricesCore.AccelerateWrapper` is a thin, allocation-aware wrapper over Apple's
`libSparse.dylib` (provided by the system Accelerate framework) used internally for sparse
linear solves on macOS. Non-Apple builds load stub fallbacks that throw on use. None of
these symbols are exported from `PowerMatricesCore`.

```@autodocs
Modules = [PowerMatricesCore.AccelerateWrapper]
```
