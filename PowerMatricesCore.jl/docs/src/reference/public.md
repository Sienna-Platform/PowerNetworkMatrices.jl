# Public API Reference

```@autodocs
Modules = [PowerMatricesCore, PowerMatricesCore.Pivoting]
Public = true
Filter = t -> !(t in (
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
))
```
