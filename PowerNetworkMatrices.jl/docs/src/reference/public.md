# Public API Reference

```@autodocs
Modules = [PowerNetworkMatrices]
Public = true
```

## Names from PowerMatricesCore

The linear solver names are in [Linear solvers](@ref linear_solver_api). `PowerNetworkMatrices`
re-exports these other names:

```@autodocs
Modules = [PowerMatricesCore]
Filter = t -> t in (
    PowerMatricesCore.AutoTolerance,
    PowerMatricesCore.discover_data_precision,
    PowerMatricesCore.ArcModification,
    PowerMatricesCore.ShuntModification,
    PowerMatricesCore.ContingencySpec,
    PowerMatricesCore.NetworkModification,
    PowerMatricesCore.PostContingencyNetwork,
    PowerMatricesCore.get_contingency_change,
    PowerMatricesCore.cache_statistics,
    PowerMatricesCore.clear_caches!,
    PowerMatricesCore.BranchOutageTable,
    PowerMatricesCore.get_outage_rows,
    PowerMatricesCore.get_outage_ids,
    PowerMatricesCore.get_outage_opens_arc,
    PowerMatricesCore.get_outage_member,
    PowerMatricesCore.BranchArcTable,
    PowerMatricesCore.BranchReductionTable,
    PowerMatricesCore.branch_reduction,
    PowerMatricesCore.branch_surviving_bus,
    PowerMatricesCore.get_branch_kind,
    PowerMatricesCore.get_branch_id,
    PowerMatricesCore.get_branch_parent,
    PowerMatricesCore.get_branch_sign,
    PowerMatricesCore.get_branch_susceptance,
    PowerMatricesCore.get_branch_alpha,
    PowerMatricesCore.get_branch_arc_count,
    PowerMatricesCore.branch_flows,
    PowerMatricesCore.compute_woodbury_factors,
    PowerMatricesCore.apply_woodbury_correction,
    PowerMatricesCore.YBUS_ELTYPE,
    PowerMatricesCore.BRANCH_REDUCTION_HAS_ARC,
    PowerMatricesCore.BRANCH_REDUCTION_RADIAL,
    PowerMatricesCore.BRANCH_REDUCTION_ZERO_IMPEDANCE,
    PowerMatricesCore.BRANCH_REDUCTION_WARD,
    PowerMatricesCore.BRANCH_REDUCTION_NOT_IN_NETWORK,
)
```

## [Linear solvers](@id linear_solver_api)

[Reuse a Sparse Factorization](@ref) gives the contract and examples. `PNM.solve!` and
`PNM.is_factored` are public but not exported, because other packages export a `solve!`.

```@autodocs
Modules = [PowerMatricesCore, PowerMatricesCore.Pivoting]
Filter = t -> t in (
    PowerMatricesCore.LinearSolverCache,
    PowerMatricesCore.LinearSolverType,
    PowerMatricesCore.linear_solver_backend,
    PowerMatricesCore.Pivoting,
    PowerMatricesCore.Pivoting.Value,
    PowerMatricesCore.factor!,
    PowerMatricesCore.remember_order!,
    PowerMatricesCore.amd_order,
    PowerMatricesCore.start_sequence!,
    PowerMatricesCore.worker_cache,
    PowerMatricesCore.solve!,
    PowerMatricesCore.is_factored,
    PowerMatricesCore.tsolve!,
    PowerMatricesCore.condest!,
    PowerMatricesCore.solve_w_refinement,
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

## Core names that PowerNetworkMatrices does not export

These names are documented here but not exported. Use them qualified, for example
`PowerMatricesCore.Winding`.

```@autodocs
Modules = [PowerMatricesCore]
Filter = t -> t in (
    PowerMatricesCore.Winding,
    PowerMatricesCore.ContingencyStageCache,
    PowerMatricesCore.worker_core,
    PowerMatricesCore.worker_network_data,
)
```
