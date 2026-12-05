# Bulk cache population for the lazy virtual network matrices.
#
# `getindex` on a `VirtualPTDF` / `VirtualLODF` / `VirtualMODF` computes one row
# at a time, issuing a single right-hand-side (RHS) linear solve per row through
# the shared `VirtualFactorCore` ABA factorization. When the optimization-problem
# build queries many rows (every monitored branch, every contingency), those
# solves dominate.
#
# `populate_cache` amortizes that cost: it gathers the requested rows, builds a
# single sparse RHS matrix of the corresponding `BA` columns, and solves them
# all in one batched call via the backend's `solve_sparse!` (KLU or Apple
# Accelerate). A batched solve reuses the factorization's working set across
# columns and issues one libklu/libSparse call per block of 64 instead of one
# per row, which is markedly faster on large systems. The resulting rows are
# pinned in the row cache so later `getindex` calls are pure cache hits.

# --- Backend dispatch: batched (multi-RHS) sparse solve --------------------

# KLU's `solve_sparse!` is imported unqualified into PNM; Apple Accelerate's is
# reached through the `AccelerateWrapper` module (mirrors `ptdf_calculations.jl`).
_solve_multi_rhs!(
    K::KLULinSolveCache{Float64},
    B::SparseArrays.SparseMatrixCSC{Float64, Int},
    out::Matrix{Float64},
) = solve_sparse!(K, B, out)

_solve_multi_rhs!(
    K::AAFactorCache,
    B::SparseArrays.SparseMatrixCSC{Float64, Int},
    out::Matrix{Float64},
) = AccelerateWrapper.solve_sparse!(K, B, out)

"""
    _solve_arc_columns(core, arc_rows) -> Matrix{Float64}

Solve `ABA · X = BA[valid_ix, arc_rows]` for all requested arcs at once,
returning the `(n_valid × length(arc_rows))` dense solution. The caller must
hold `core.solver_lock` (the batched solve mutates the factorization's scratch).
"""
function _solve_arc_columns(core::VirtualFactorCore, arc_rows::Vector{Int})
    valid_ix = core.valid_ix
    B = core.BA[valid_ix, arc_rows]
    out = Matrix{Float64}(undef, length(valid_ix), length(arc_rows))
    _solve_multi_rhs!(core.K, B, out)
    return out
end

# --- Component resolution --------------------------------------------------

# Resolve a user-supplied component to an integer arc/row index. Accepts the
# same identifiers as `getindex`: an integer index, an arc bus-pair tuple, or a
# branch name.
_resolve_arc_index(::PowerNetworkMatrix, c::Integer) = Int(c)
_resolve_arc_index(mat::PowerNetworkMatrix, c::Tuple{Int, Int}) = get_arc_lookup(mat)[c]
function _resolve_arc_index(mat::PowerNetworkMatrix, c::AbstractString)
    _, arc = get_branch_multiplier(mat, String(c))
    return get_arc_lookup(mat)[arc]
end

# --- VirtualPTDF -----------------------------------------------------------

# Shared by VirtualPTDF and VirtualLODF: solve the rows not yet cached in one batch, let
# `build_rows(sol, new_rows)` turn the solutions into stored rows outside the cache lock (the
# scatter and sparsify dominate), insert them under `cache_lock`, then pin every row.
function _populate_rows!(
    build_rows::F,
    mat::Union{VirtualPTDF, VirtualLODF},
    rows::Vector{Int},
) where {F}
    core = get_core(mat)
    cache = get_cache(mat)
    cache_lock = get_cache_lock(mat)
    new_rows = @lock cache_lock Int[r for r in rows if !haskey(cache, r)]

    if !isempty(new_rows)
        sol = @lock core.solver_lock _solve_arc_columns(core, new_rows)
        stored_rows = build_rows(sol, new_rows)
        @lock cache_lock begin
            for (j, r) in enumerate(new_rows)
                haskey(cache, r) && continue  # lost a race; keep the winner
                set_persistent_row!(cache, r, stored_rows[j])
            end
        end
    end

    @lock cache_lock begin
        for r in rows
            pin_row!(cache, r)
        end
    end
    return nothing
end

"""
    populate_cache(vptdf::VirtualPTDF, components) -> Nothing

Precompute and pin the PTDF rows for an iterable of `components`, using a single
batched multi-RHS solve instead of one solve per row. `components` may mix
integer arc indices, arc bus-pair tuples `(from, to)`, and branch-name strings.

Populated rows are added to the cache's persistent set, so subsequent
`vptdf[component, :]` queries are cache hits and are never evicted by later lazy
lookups. Use this before an optimization-problem build to amortize the linear
solves over the monitored branch set. Pinned rows count against the cache
capacity, so populating more rows than `max_cache_size` holds is an error.

$(TYPEDSIGNATURES)
"""
function populate_cache(vptdf::VirtualPTDF, components)
    rows = unique(Int[_resolve_arc_index(vptdf, c) for c in components])
    isempty(rows) && return nothing
    core = get_core(vptdf)
    dist_slack_normalized = get_dist_slack_normalized(vptdf)
    use_dist_slack = _use_dist_slack(vptdf)
    cutoff = get_cutoff(core)
    return _populate_rows!(vptdf, rows) do sol, new_rows
        # `apply_cutoff` returns `full` unchanged when the cutoff is a no-op, so allocate
        # a fresh `full` per row to avoid aliasing one buffer across stored rows.
        stored_rows = Vector{RowCacheValue}(undef, length(new_rows))
        for j in eachindex(new_rows)
            full =
                _gather_to_buses!(zeros(size(core.BA, 1)), core.valid_ix, view(sol, :, j))
            if use_dist_slack
                apply_dist_slack!(full, core, dist_slack_normalized)
            end
            stored_rows[j] = apply_cutoff(cutoff, full)
        end
        return stored_rows
    end
end

# --- VirtualLODF -----------------------------------------------------------

"""
    populate_cache(vlodf::VirtualLODF, components) -> Nothing

Precompute and pin the LODF rows for an iterable of `components` (integer arc
indices, arc bus-pair tuples, or branch-name strings) using a single batched
multi-RHS solve. The post-contingency scaling `(A · B⁻¹ · BA) .* inv_PTDF_A_diag`
is applied to all requested rows at once via one sparse-dense product.

Populated rows are pinned in the cache so later `vlodf[component, :]` queries
are cache hits. Pinned rows count against the cache capacity, so populating more
rows than `max_cache_size` holds is an error.

$(TYPEDSIGNATURES)
"""
function populate_cache(vlodf::VirtualLODF, components)
    rows = unique(Int[_resolve_arc_index(vlodf, c) for c in components])
    isempty(rows) && return nothing
    core = get_core(vlodf)
    inv_PTDF_A_diag = get_inv_PTDF_A_diag(vlodf)
    cutoff = get_cutoff(core)
    return _populate_rows!(vlodf, rows) do sol, new_rows
        # Scatter each solved column back to full-bus space, then apply the
        # LODF map to every column at once: L = (A · Tmp) .* inv_PTDF_A_diag.
        tmp = zeros(length(core.temp_data[1]), length(new_rows))
        for j in eachindex(new_rows)
            _gather_to_buses!(view(tmp, :, j), core.valid_ix, view(sol, :, j))
        end
        lodf_cols = core.A * tmp                   # (n_arcs × length(new_rows))
        lodf_cols .*= inv_PTDF_A_diag              # broadcast per-arc scaling down columns
        stored_rows = Vector{RowCacheValue}(undef, length(new_rows))
        for (j, r) in enumerate(new_rows)
            lodf_cols[r, j] = -1.0                 # self-element convention
            stored_rows[j] = apply_cutoff(cutoff, lodf_cols[:, j])
        end
        return stored_rows
    end
end

# --- VirtualMODF -----------------------------------------------------------

# Resolve a contingency identifier to the `NetworkModification` used as the
# cache key. Accepts a modification, a `ContingencySpec`, a registered
# `PSY.Outage`, or a registered outage id.
_resolve_modification(::VirtualMODF, mod::NetworkModification) = mod
_resolve_modification(::VirtualMODF, ctg::ContingencySpec) = ctg.modification
function _resolve_modification(vmodf::VirtualMODF, outage::PSY.Outage)
    return _resolve_modification(vmodf, IS.get_id(outage))
end
function _resolve_modification(vmodf::VirtualMODF, id::Int)
    contingency_cache = get_registered_contingencies(vmodf)
    haskey(contingency_cache, id) || error(
        "Contingency (id=$id) is not registered. Construct the VirtualMODF " *
        "with the system containing this outage, or pass the NetworkModification " *
        "/ ContingencySpec directly. Only `PSY.UnplannedOutage`s are registered automatically.",
    )
    return contingency_cache[id].modification
end

# Resolve a monitored arc identifier to its row index. Tuples go through
# `_monitored_arc_index` so an arc that was reduced away yields VirtualMODF's
# descriptive error instead of a raw KeyError.
_resolve_monitored_index(::VirtualMODF, m::Integer) = Int(m)
_resolve_monitored_index(vmodf::VirtualMODF, m::Tuple{Int, Int}) =
    _monitored_arc_index(vmodf, m)

"""
    _woodbury_factors_from_base(core, base_full, modifications, n_bus) -> WoodburyFactors

Woodbury factors of `modifications` on the base network, reusing each modified arc's
pre-contingency solve: `base_full` maps each modified arc index to `B⁻¹ · BA[:, arc]` in
full-bus space, which gives the arc-form `Z` with no further solve. A node-pair basis solves
its columns on `core`.
"""
function _woodbury_factors_from_base(
    core::VirtualFactorCore,
    base_full::Dict{Int, Vector{Float64}},
    modifications::Vector{ArcModification},
    n_bus::Int,
)::WoodburyFactors
    arc_sus = core.arc_susceptances
    # Z[:, j] = B⁻¹ ν_j = (B⁻¹ BA[:, e_j]) / b_{e_j}
    function arc_columns()
        kept = _changed_modifications(modifications)
        Z = Matrix{Float64}(undef, n_bus, length(kept))
        for (j, k) in enumerate(kept)
            e = modifications[k].arc_index
            Z[:, j] .= base_full[e] ./ arc_sus[e]
        end
        return Z
    end
    function columns(basis::WoodburyBasis)
        basis.arc_form && return arc_columns()
        return with_solver(
            core.K,
            core.work_ba_col,
            core.temp_data,
            core.solver_lock,
        ) do K_solver, work_ba_col, _
            return _basis_columns(core, K_solver, work_ba_col, n_bus, basis, modifications)
        end
    end
    return _base_network_factors(
        core,
        modifications,
        _post_contingency_bus_labels,
        columns,
        arc_columns,
    )
end

"""
    populate_cache(vmodf::VirtualMODF, contingencies; monitored) -> Nothing

Precompute and pin the post-contingency PTDF rows for an iterable of
`contingencies`, each evaluated over the user-supplied `monitored` arc set, using
batched multi-RHS solves.

`contingencies` may mix `NetworkModification`, `ContingencySpec`, registered
`PSY.Outage`, and registered outage UUIDs. `monitored` is an iterable of arc
identifiers (integer indices or bus-pair tuples).

The acceleration comes from a single batched solve over the union of all arcs
referenced — every contingency's modified arcs plus every monitored arc. Because
the pre-contingency solve for a monitored arc is contingency-independent, it is
computed once and reused across all contingencies; the Woodbury factors per
contingency are then assembled from these precomputed solves, with one further
solve per column only for a modification whose minimal-rank basis is not in arc
form. This replaces the `O(n_contingencies × (M + n_monitored))` one-at-a-time solves of
repeated `getindex` with one batched solve over the distinct arcs.

Results are written into the per-contingency row caches (and Woodbury cache) and
pinned, so subsequent `vmodf[monitored, contingency]` queries are cache hits.

$(TYPEDSIGNATURES)
"""
function populate_cache(vmodf::VirtualMODF, contingencies; monitored)
    core = get_core(vmodf)
    row_caches = get_row_caches(vmodf)
    woodbury_cache = get_woodbury_cache(vmodf)
    n_bus = length(core.temp_data[1])
    cutoff = get_cutoff(core)
    arc_sus = core.arc_susceptances

    @lock core.solver_lock begin
        # Resolve under the lock: `_resolve_modification` reads `contingency_cache`
        # for UUID/Outage inputs, so resolving here (not before the lock) matches
        # `getindex` and avoids racing with `clear_all_caches!`.
        mods = unique(
            NetworkModification[_resolve_modification(vmodf, c) for c in contingencies],
        )
        mon_idx = unique(Int[_resolve_monitored_index(vmodf, m) for m in monitored])
        (isempty(mods) || isempty(mon_idx)) && return nothing

        # Union of all arcs needing a pre-contingency solve: monitored arcs and
        # every contingency's arcs whose susceptance changes.
        arc_set = Set{Int}(mon_idx)
        for mod in mods
            for am in mod.arc_modifications
                iszero(am.delta_b) || push!(arc_set, am.arc_index)
            end
        end
        all_arcs = collect(arc_set)

        # One batched solve for B⁻¹ BA[:, arc] over the distinct arcs.
        sol = _solve_arc_columns(core, all_arcs)
        valid_ix = core.valid_ix
        base_full = Dict{Int, Vector{Float64}}()
        sizehint!(base_full, length(all_arcs))
        for (j, arc) in enumerate(all_arcs)
            base_full[arc] = _gather_to_buses!(zeros(n_bus), valid_ix, view(sol, :, j))
        end

        arc_mods = [_arc_modification_vector(mod) for mod in mods]
        # The base network needs no correction, so it has no factors.
        factors = Vector{Union{Nothing, WoodburyFactors}}(nothing, length(mods))
        for (k, mod) in enumerate(mods)
            mod == _BASE_NETWORK && continue
            factors[k] = get!(woodbury_cache, mod) do
                _woodbury_factors_from_base(core, base_full, arc_mods[k], n_bus)
            end
        end
        # Each modification's row cache, looked up once; a slot stays unassigned until the
        # modification has a row cache.
        rcs = Vector{RowCache{RowCacheValue}}(undef, length(mods))
        for (k, mod) in enumerate(mods)
            haskey(row_caches, mod) && (rcs[k] = row_caches[mod])
        end
        for m in mon_idx
            pending = Int[]
            for k in eachindex(mods)
                if isassigned(rcs, k) && haskey(rcs[k], m)
                    pin_row!(rcs[k], m)
                else
                    push!(pending, k)
                end
            end
            isempty(pending) && continue
            plans = [
                _base_topology_row_plan(core, m, arc_mods[k], factors[k]) for k in pending
            ]
            # base_full[m] is read for no other monitored arc, so its rows may take it.
            z_base = base_full[m] ./ arc_sus[m]
            rows = _evaluate_row_plans(core, m, plans, base_full[m], z_base)
            # Row caches are created once their rows exist, so a solve that throws leaves none.
            for (k, row) in zip(pending, rows)
                isassigned(rcs, k) ||
                    (rcs[k] = get!(() -> _new_modf_row_cache(vmodf), row_caches, mods[k]))
                set_persistent_row!(rcs[k], m, apply_cutoff(cutoff, row))
            end
        end
    end
    return nothing
end
