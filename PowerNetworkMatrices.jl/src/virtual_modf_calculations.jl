"""
The Virtual Multiple Outage Distribution Factor (VirtualMODF) structure computes
post-contingency PTDF rows lazily for registered contingencies using the
Woodbury matrix identity (van Dijk et al. Eq. 29).

Contingencies are resolved from `PSY.UnplannedOutage` supplemental attributes at
construction time. `PSY.PlannedOutage`s are not contingencies and are not registered.
After registration, the System is not needed for queries.

Internally the factorization and topology live in a private
[`VirtualFactorCore`](@ref) held in the `core` field; the VirtualMODF only adds
the contingency-specific caches. A single core can be shared with a
`VirtualPTDF` / `VirtualLODF` so the factorization is computed once.

Caching is two-tiered:
- Woodbury factors (M KLU solves) are cached per contingency
- PTDF rows (1 KLU solve each) are cached per (monitored_arc, contingency) via
  one RowCache per contingency

# Thread-safety

Concurrent `getindex` is safe but serialized: the core's `solver_lock` (a
`ReentrantLock`) is held for the full body of `getindex`, `clear_caches!`, and
`clear_all_caches!`, so Dict mutations on the cache structures and the libklu
solves it wraps all run under a single mutex.

# Fields
- `core::VirtualFactorCore`:
        Shared factorization/topology container (see [`VirtualFactorCore`](@ref)).
        `PTDF_A_diag` and `branch_susceptances_by_arc` are computed lazily on the
        core and shared with any other wrapper using the same core.
- `contingency_cache::Dict{Int, ContingencySpec}`:
        Resolved contingencies keyed by outage UUID.
- `woodbury_cache::Dict{NetworkModification, WoodburyFactors}`:
        Precomputed Woodbury factors keyed by modification.
- `row_caches::Dict{NetworkModification, RowCache{RowCacheValue}}`:
        One `RowCache` per modification.
- `max_cache_size_bytes::Int`:
        Max cache size in bytes per contingency.
"""
struct VirtualMODF{Ax <: NTuple{2, Vector}, L <: NTuple{2, Dict}, K} <:
       PowerNetworkMatrix{Float64}
    core::VirtualFactorCore{Ax, L, K}
    contingency_cache::Dict{Int, ContingencySpec}
    woodbury_cache::Dict{NetworkModification, WoodburyFactors}
    row_caches::Dict{NetworkModification, RowCache{RowCacheValue}}
    max_cache_size_bytes::Int
end

# --- Field forwarding ---

# Forward non-wrapper field reads to the core. The lazy `PTDF_A_diag` /
# `branch_susceptances_by_arc` are special-cased so reads trigger the core's
# lazy compute (and back-compat reads like `vmodf.PTDF_A_diag` keep working).
function Base.getproperty(vmodf::VirtualMODF, name::Symbol)
    if name === :core ||
       name === :contingency_cache ||
       name === :woodbury_cache ||
       name === :row_caches ||
       name === :max_cache_size_bytes
        return getfield(vmodf, name)
    end
    name === :PTDF_A_diag && return get_PTDF_A_diag(get_core(vmodf))
    name === :branch_susceptances_by_arc &&
        return get_branch_susceptances_by_arc(get_core(vmodf))
    return _core_property(get_core(vmodf), name)
end

# --- Accessors ---

# Field getters. `getfield` is confined to these (and the `getproperty` hook
# above), so the rest of the file reads the wrapper's own fields through proper
# accessors instead of `getfield`.
get_core(M::VirtualMODF) = getfield(M, :core)
get_woodbury_cache(M::VirtualMODF) = getfield(M, :woodbury_cache)
get_row_caches(M::VirtualMODF) = getfield(M, :row_caches)
get_max_cache_size_bytes(M::VirtualMODF) = getfield(M, :max_cache_size_bytes)

# Accessors forward to the core; VirtualPTDF and VirtualMODF share them.
for f in (
    :get_axes, :get_lookup, :get_ref_bus, :get_ref_bus_position,
    :get_network_reduction_data, :get_branch_catalog, :get_arc_lookup, :get_bus_lookup,
    :get_arc_axis, :get_bus_axis, :get_tol, :get_cutoff, :get_system_uuid,
    :_get_BA, :_get_arc_susceptances, :_get_valid_ix,
)
    @eval $f(M::Union{VirtualPTDF, VirtualMODF}) = $f(get_core(M))
end

"""
$(TYPEDSIGNATURES)

Return `H[e, e]` for each arc `e`. Triggers the core's lazy compute on first
call and returns the cached vector thereafter.
"""
get_PTDF_A_diag(vmodf::VirtualMODF) = get_PTDF_A_diag(get_core(vmodf))

"""
    get_registered_contingencies(vmodf::VirtualMODF) -> Dict{Int, ContingencySpec}

Return the cached contingency registrations for inspection.
"""
get_registered_contingencies(vmodf::VirtualMODF) = getfield(vmodf, :contingency_cache)

# --- Base interface ---

function Base.show(io::IO, ::MIME{Symbol("text/plain")}, array::VirtualMODF)
    summary(io, array)
    isempty(array) && return
    println(io, ":")
    print(
        io,
        "VirtualMODF with $(length(get_registered_contingencies(array))) registered contingencies",
    )
    return
end

# A VirtualMODF holds no dense data, so the generic `PowerNetworkMatrix` method, which prints
# `data`, does not apply.
function Base.show(io::IO, array::VirtualMODF)
    summary(io, array)
    print(
        io,
        " with $(length(get_registered_contingencies(array))) registered contingencies",
    )
    return
end

function Base.isempty(vmodf::VirtualMODF)
    return isempty(get_registered_contingencies(vmodf))
end

function Base.size(vmodf::VirtualMODF)
    core = get_core(vmodf)
    return (length(core.axes[1]), length(core.axes[2]))
end

Base.setindex!(::VirtualMODF, _, idx...) = error("Operation not supported by VirtualMODF")
Base.setindex!(::VirtualMODF, _, ::CartesianIndex) =
    error("Operation not supported by VirtualMODF")

# --- Constructors ---

"""
    VirtualMODF(sys::PSY.System; kwargs...) -> VirtualMODF

Build a VirtualMODF from a PowerSystems System. Automatically registers all
`PSY.UnplannedOutage` supplemental attributes found in the system. Planned outages
are not contingencies and are ignored.

The buses of every outaged component and the components each outage declares
monitored (`get_monitored_components`) are automatically added to the irreducible
set before the base `Ybus` is built. `WardReduction.study_buses` define the
retained network rather than exempting buses, so — when outages are
auto-registered (`automatically_register_outages`) — they are validated against
the contingencies and a branch outside the study area is an error, not silently
covered. This is mandatory: the
ABA/Woodbury solve runs on the reduced network, so a branch in a contingency must
survive every reduction step, including the zero-impedance reduction that is
auto-applied during `Ybus` construction.

# Keyword Arguments
- `linear_solver::String = _default_linear_solver()`: Linear solver for the
        ABA factorization. Options: "KLU", "AppleAccelerate". Defaults to
        "AppleAccelerate" on macOS and "KLU" elsewhere.
- `tol::Union{Float64, AutoTolerance}`: Tolerance for row sparsification.
        A `Float64` applies a fixed absolute cutoff; an [`AutoTolerance`](@ref)
        (the default) applies a relative per-row cutoff so requested columns stay
        sparse on large systems.
- `max_cache_size::Int`: Max cache size in MiB per contingency (default: MAX_CACHE_SIZE_MiB)
- `network_reductions::Vector{NetworkReduction}`: Network reductions to apply
- `irreducible_buses::IS.ComponentSelector`: Components whose buses the network reductions must
        keep (see [`get_irreducible_bus_numbers`](@ref)). Default: `IS.make_selector()`
- `automatically_register_outages::Bool`: Register all system `PSY.UnplannedOutage` attributes (default: true)
- `closed_switches`: passed to [`Ybus`](@ref), which includes the switches as closed and
        keeps their buses out of the reductions
"""
function VirtualMODF(
    sys::PSY.System;
    linear_solver::String = _default_linear_solver(),
    tol::Union{Float64, AutoTolerance} = DEFAULT_AUTO_TOLERANCE,
    max_cache_size::Int = MAX_CACHE_SIZE_MiB,
    network_reductions::Vector{NetworkReduction} = NetworkReduction[],
    irreducible_buses::IS.ComponentSelector = IS.make_selector(),
    automatically_register_outages::Bool = true,
    kwargs...,
)
    user_irreducible = get_irreducible_bus_numbers(sys, irreducible_buses)
    resolve_linear_solver(linear_solver)

    # Split so the zero-impedance entry reaches `Ybus` (which applies it first) instead of
    # the manual loop below, which would apply it a second time.
    network_reductions, zero_impedance_reduction =
        _split_zero_impedance_reduction(network_reductions)

    # Outage/monitored buses are auto-protected so contingency branches survive
    # reduction. Collect them from `sys` before building the base Ybus and fold
    # them into the irreducible set so the auto-applied zero-impedance reduction
    # never merges away a monitored/outaged branch endpoint in the first place.
    # Registering an outage with previously-unseen monitored components after
    # construction shifts this set and requires rebuilding the MODF.
    protected_buses =
        _restrict_to_study_areas!(_collect_protected_buses(sys), network_reductions)
    applied_irreducible = union(user_irreducible, protected_buses)

    # Build the base Ybus with the combined irreducible set (zero-impedance reduction
    # auto-applied here honors it); this is the starting point for further reductions.
    Ymatrix = _build_ybus(
        sys,
        applied_irreducible;
        network_reductions = NetworkReduction[zero_impedance_reduction],
        kwargs...,
    )

    # radial/degree-two read the container's irreducible set (already seeded above by
    # `_build_ybus`). Ward's `study_buses` defines the retained network rather
    # than exempting buses, so it is validated against the contingencies — but only the ones
    # this MODF will actually register.
    automatically_register_outages &&
        _validate_ward_contingency_coverage(network_reductions, sys)
    for reduction in network_reductions
        Ymatrix = build_reduced_ybus(Ymatrix, sys, reduction)
    end

    core = VirtualFactorCore(
        Ymatrix;
        linear_solver = linear_solver,
        tol = tol,
        system_uuid = PSY.get_system_uuid(sys),
    )

    return VirtualMODF(
        core,
        sys;
        max_cache_size = max_cache_size,
        automatically_register_outages = automatically_register_outages,
    )
end

"""
    VirtualMODF(core::VirtualFactorCore, sys::PSY.System; kwargs...) -> VirtualMODF

Wrap an existing [`VirtualFactorCore`](@ref) in a VirtualMODF and register the
system's outages, sharing one factorization across multiple virtual matrices.

The core arrives already reduced and factorized, so this path cannot protect the outaged
and monitored buses the way `VirtualMODF(sys; ...)` does. Registration therefore validates
each outage against the core's surviving arcs and errors when a reduction ate one. Reduce
the core with those components in the `irreducible_buses` selector, or build from the system
instead.
"""
function VirtualMODF(
    core::VirtualFactorCore,
    sys::PSY.System;
    max_cache_size::Int = MAX_CACHE_SIZE_MiB,
    automatically_register_outages::Bool = true,
)
    vmodf = VirtualMODF(core; max_cache_size = max_cache_size)

    # Auto-register all outage attributes from the system
    automatically_register_outages && _register_all_outages!(vmodf, sys)

    return vmodf
end

"""
    VirtualMODF(core::VirtualFactorCore; max_cache_size) -> VirtualMODF

Wrap `core` in a VirtualMODF with no registered contingencies and empty caches.
"""
function VirtualMODF(core::VirtualFactorCore; max_cache_size::Int = MAX_CACHE_SIZE_MiB)
    return VirtualMODF(
        core,
        Dict{Int, ContingencySpec}(),
        Dict{NetworkModification, WoodburyFactors}(),
        Dict{NetworkModification, RowCache{RowCacheValue}}(),
        max_cache_size * MiB,
    )
end

"""
    VirtualMODF(vptdf::VirtualPTDF, sys::PSY.System; kwargs...) -> VirtualMODF

Build a VirtualMODF that reuses an existing `VirtualPTDF`'s factorization. The
two objects share the same [`VirtualFactorCore`](@ref), so the ABA matrix is
factorized only once. Same reduction caveat as VirtualMODF(core, sys).
"""
function VirtualMODF(vptdf::VirtualPTDF, sys::PSY.System; kwargs...)
    return VirtualMODF(get_core(vptdf), sys; kwargs...)
end

"""
    _validate_transmission_survived(sys, outage, mod, closed_switches)

For an outage whose ACTransmission components resolved to no arc modifications: throw when
any is in service (a reduction eliminated it, so every query would return the base-case row);
warn when all are out of service (a legitimate no-op). A component is in service when it is
available and, for a switch, closed by its status or named in `closed_switches`. This is the
only survive-check possible on a core that was reduced before outages were known.
"""
function _validate_transmission_survived(
    sys::PSY.System,
    outage::PSY.Outage,
    mod::NetworkModification,
    closed_switches::Set{String},
)
    isempty(mod.arc_modifications) || return
    transmission =
        collect(
            PSY.get_associated_components(sys, outage; component_type = PSY.ACTransmission),
        )
    isempty(transmission) && return
    in_service = filter(c -> _in_service(c, closed_switches), transmission)
    if isempty(in_service)
        @warn "Outage (label=$(mod.label)) references only out-of-service transmission " *
              "component(s) $(join(sort!([PSY.get_name(c) for c in transmission]), ", ")); " *
              "they carry no flow, so this contingency is a no-op and every query returns " *
              "the base-case row." maxlog = 5
        return
    end
    names = sort!([PSY.get_name(c) for c in in_service])
    throw(
        IS.ConflictingInputsError(
            "Outage (label=$(mod.label)) references in-service transmission component(s) \
            $(join(names, ", ")) that a network reduction eliminated; every query would \
            return the base-case row. Build with \
            VirtualMODF(sys; network_reductions = ...) or select them with \
            irreducible_buses.",
        ),
    )
end

# --- Outage registration ---

_warn_or_rethrow_failed_outage(e::Union{ErrorException, UnsupportedOutageError}) =
    @warn "Could not register outage: $(e.msg)"
_warn_or_rethrow_failed_outage(e) = rethrow()

"""
    _register_all_outages!(vmodf, sys)

Bulk-register all `PSY.UnplannedOutage` supplemental attributes in the system.
`PSY.PlannedOutage`s are not contingencies and are skipped.
Called automatically by the VirtualMODF constructor.
"""
function _register_all_outages!(vmodf::VirtualMODF, sys::PSY.System)
    count = 0
    for outage in PSY.get_supplemental_attributes(PSY.UnplannedOutage, sys)
        try
            _register_outage!(vmodf, sys, outage)
            count += 1
        catch e
            _warn_or_rethrow_failed_outage(e)
        end
    end

    if iszero(count)
        @warn "No unplanned outage supplemental attributes found in system. " *
              "VirtualMODF contingency cache is empty."
    else
        @info "Registered $count contingencies from system outage attributes."
    end
    return
end

"""
    _register_outage!(vmodf, sys, outage) -> ContingencySpec

Resolve an Outage supplemental attribute to a ContingencySpec and cache it.
Delegates to `NetworkModification(mat, sys, outage)` for the resolution logic.
"""
function _register_outage!(vmodf::VirtualMODF, sys::PSY.System, outage::PSY.Outage)
    contingency_cache = get_registered_contingencies(vmodf)
    outage_id = IS.get_id(outage)
    if haskey(contingency_cache, outage_id)
        @warn "Outage with UUID $(outage_id) is already registered; skipping."
        return
    end
    mod = NetworkModification(vmodf, sys, outage)
    _validate_transmission_survived(sys, outage, mod,
        get_closed_switches(get_reductions(get_network_reduction_data(vmodf))))
    contingency_cache[outage_id] = ContingencySpec(outage_id, mod)
    return
end

# --- Woodbury factor computation ---

"""
    _get_woodbury_factors(vmodf, mod) -> WoodburyFactors

Return cached Woodbury factors for a modification, computing them on a miss.
Caller holds the core `solver_lock`; the inner `_compute_woodbury_factors`
re-enters that same lock (it's a `ReentrantLock`).
"""
function _get_woodbury_factors(vmodf::VirtualMODF, mod::NetworkModification)
    # Use the do-block form, NOT `get!(dict, key, default)`: Julia evaluates
    # function arguments eagerly, so the 3-arg form would run the M KLU solves
    # on every call (cache hit included), defeating the cache.
    return get!(get_woodbury_cache(vmodf), mod) do
        _compute_woodbury_factors(vmodf, _arc_modification_vector(mod))
    end
end

"""
    _compute_modf_entry(vmodf, monitored_idx, mod) -> Vector{Float64}

Compute the post-modification PTDF row for a monitored arc under the given modification.

For N-1 contingencies, the result satisfies:
    post_ptdf[mon, :] = pre_ptdf[mon, :] + LODF[mon, e] * pre_ptdf[e, :]
"""
function _compute_modf_entry(
    vmodf::VirtualMODF,
    monitored_idx::Int,
    mod::NetworkModification,
)::Vector{Float64}
    plan = _modf_row_plan(vmodf, monitored_idx, mod)
    return only(_rows_from_plans(get_core(vmodf), monitored_idx, (plan,)))
end

# Plan of monitored arc `m`'s row under `mod`, from the base network. The modification's
# factors are cached even when this row is the zero row, since its other rows need them. The
# base network needs no correction, so it has no factors.
function _modf_row_plan(vmodf::VirtualMODF, m::Int, mod::NetworkModification)::_RowPlan
    wf = mod == _BASE_NETWORK ? nothing : _get_woodbury_factors(vmodf, mod)
    return _base_topology_row_plan(get_core(vmodf), m, _arc_modification_vector(mod), wf)
end

# Per-modification row cache: one n_bus-long row per monitored arc.
function _new_modf_row_cache(vmodf::VirtualMODF)
    n_arcs, n_bus = size(vmodf)
    return RowCache(
        get_max_cache_size_bytes(vmodf),
        Set{Int}(),
        n_bus * sizeof(Float64),
        n_arcs,
    )
end

# --- getindex: by integer monitored index + NetworkModification ---

"""
Get the post-modification PTDF row for monitored arc `monitored_idx` under `mod`.
Uses per-modification RowCache for LRU-eviction caching.
An arc in an island that holds no base reference bus gets the all-zero row.

$(TYPEDSIGNATURES)
"""
function Base.getindex(vmodf::VirtualMODF, monitored_idx::Int, mod::NetworkModification)
    core = get_core(vmodf)
    row_caches = get_row_caches(vmodf)
    cutoff = get_cutoff(vmodf)
    return @lock core.solver_lock begin
        rc = get!(() -> _new_modf_row_cache(vmodf), row_caches, mod)
        if haskey(rc, monitored_idx)
            return copy(rc[monitored_idx])
        end
        row = _compute_modf_entry(vmodf, monitored_idx, mod)
        stored = apply_cutoff(cutoff, row)
        rc[monitored_idx] = stored
        copy(stored)
    end
end

# Row index for a monitored arc, with a clear error when it was reduced away (else
# a raw KeyError). Only the canonical (from, to) orientation is accepted.
function _monitored_arc_index(vmodf::VirtualMODF, monitored::Tuple{Int, Int})
    arc_lookup = get_arc_lookup(vmodf)
    haskey(arc_lookup, monitored) && return arc_lookup[monitored]
    error(
        "Monitored arc $monitored is not present in the reduced network; it was " *
        "likely eliminated by a network reduction. Declare this branch as a " *
        "monitored component on the outage (`get_monitored_components`) so its " *
        "buses are protected from reduction.",
    )
end

"""
Arc-tuple indexed version of getindex for VirtualMODF with NetworkModification.

$(TYPEDSIGNATURES)
"""
function Base.getindex(
    vmodf::VirtualMODF,
    monitored::Tuple{Int, Int},
    mod::NetworkModification,
)
    m_idx = _monitored_arc_index(vmodf, monitored)
    return vmodf[m_idx, mod]
end

"""
    get_post_modification_ptdf_rows(vmodf::VirtualMODF, monitored, mods) -> Vector{Union{Vector{Float64}, SparseVector{Float64, Int}}}

The PTDF rows of one monitored arc (an index or a bus pair) under each modification in
`mods`, from a single solve of the arc's base column: `rows[i] == vmodf[monitored, mods[i]]`,
bit for bit. An empty modification gives the base-network row, as in
[`get_ptdf_row`](@ref); a modification taking the monitored arc out of service gives the
zero row. An arc in an island that holds no base reference bus gets the all-zero row. Each
modification's Woodbury factors are cached as for `getindex`.

Rows are read from and written to the per-modification row caches exactly as
`vmodf[monitored, mods[i]]` would, so mixing this function with `getindex` sees one cache
state. A modification whose row is cached needs no correction; when every row is cached no
solve runs. The core's `solver_lock` is held for the whole call. The caller owns the
returned copies.
"""
function get_post_modification_ptdf_rows(
    vmodf::VirtualMODF,
    monitored::Union{Int, Tuple{Int, Int}},
    mods::AbstractVector{NetworkModification},
)
    core = get_core(vmodf)
    m = _resolve_monitored_index(vmodf, monitored)
    row_caches = get_row_caches(vmodf)
    cutoff = get_cutoff(vmodf)
    return @lock core.solver_lock begin
        stored = Dict{NetworkModification, RowCacheValue}()
        pending = NetworkModification[]
        seen = Set{NetworkModification}()
        for mod in mods
            mod in seen && continue
            push!(seen, mod)
            rc = get!(() -> _new_modf_row_cache(vmodf), row_caches, mod)
            if haskey(rc, m)
                stored[mod] = rc[m]
            else
                push!(pending, mod)
            end
        end
        if !isempty(pending)
            plans = [_modf_row_plan(vmodf, m, mod) for mod in pending]
            for (mod, row) in zip(pending, _rows_from_plans(core, m, plans))
                value = apply_cutoff(cutoff, row)
                row_caches[mod][m] = value
                stored[mod] = value
            end
        end
        RowCacheValue[copy(stored[mod]) for mod in mods]
    end
end

# --- Post-contingency networks on scheduled topologies ---

# The network `mod` takes the base network to, as a post-contingency network on the base
# topology. `contingency_id` only labels it: hashing and equality ignore it.
_base_topology_network(mod::NetworkModification, contingency_id::Int = 0) =
    PostContingencyNetwork(_Tier2Derived(), _BASE_NETWORK, mod, mod, contingency_id)

"""
    get_ptdf_row(vmodf::VirtualMODF, arc::Tuple{Int, Int}) -> Union{Vector{Float64}, SparseVector{Float64, Int}}

The base-network PTDF row of `arc`, solved on the factorization `vmodf` shares with its
[`VirtualPTDF`](@ref) and referenced to the reference buses, with no distributed slack.
Rows are cached in `vmodf` under the empty [`NetworkModification`](@ref); the caller owns
the returned copy. The row is dense unless `vmodf`'s cutoff sparsified it, in which case it
is a `SparseVector`.
"""
function get_ptdf_row(vmodf::VirtualMODF, arc::Tuple{Int, Int})
    return vmodf[_monitored_arc_index(vmodf, arc), _BASE_NETWORK]
end

# --- getindex: by ContingencySpec (delegates to NetworkModification) ---

"""
Get the post-contingency PTDF row for monitored arc under a ContingencySpec.

$(TYPEDSIGNATURES)
"""
function Base.getindex(vmodf::VirtualMODF, monitored_idx::Int, contingency::ContingencySpec)
    return vmodf[monitored_idx, contingency.modification]
end

function Base.getindex(
    vmodf::VirtualMODF,
    monitored::Tuple{Int, Int},
    contingency::ContingencySpec,
)
    return vmodf[monitored, contingency.modification]
end

# --- getindex: by PSY.Outage (id lookup → ContingencySpec → NetworkModification) ---

"""
Get the post-contingency PTDF row for monitored arc `monitored` when outage `outage` trips.
The outage must have been registered at VirtualMODF construction time.

$(TYPEDSIGNATURES)
"""
function Base.getindex(vmodf::VirtualMODF, monitored::Int, outage::PSY.Outage)
    # Pair with the locked `empty!` in `clear_all_caches!`; without it, a
    # concurrent clear could rehash the contingency cache mid-lookup.
    mod = @lock get_core(vmodf).solver_lock _resolve_modification(vmodf, outage)
    return vmodf[monitored, mod]
end

"""
Arc-tuple indexed version of getindex by PSY.Outage.

$(TYPEDSIGNATURES)
"""
function Base.getindex(vmodf::VirtualMODF, monitored::Tuple{Int, Int}, outage::PSY.Outage)
    m_idx = _monitored_arc_index(vmodf, monitored)
    return vmodf[m_idx, outage]
end

"""
    clear_caches!(vmodf::VirtualMODF)

Clear Woodbury and row caches. Does NOT clear the contingency registration
cache — registered outages remain valid and can be queried again.
"""
function clear_caches!(vmodf::VirtualMODF)
    core = get_core(vmodf)
    @lock core.solver_lock begin
        empty!(get_woodbury_cache(vmodf))
        empty!(get_row_caches(vmodf))
    end
    return
end

"""
    retain_modifications!(vmodf::VirtualMODF, keep)

End a build: evict the cached rows, and the Woodbury factors of every modification not
named in `keep`.

Kept are the Woodbury factors of the base network and of every modification in `keep`,
matched by value, so a modification rebuilt from the same components is retained. The
base-network rows are also kept.

Every other row cache is emptied, those of retained modifications included. Rows therefore
live for one build, while the factors of the modifications still in use serve the next one.
The set of modifications is not bounded by `vmodf`, so a caller that queries new
modifications over its life, such as a topology sequence rebuilt for each simulation
window, calls this once per build. The registrations are kept, so an evicted contingency is
recomputed on its next query.
"""
function retain_modifications!(vmodf::VirtualMODF, keep)
    core = get_core(vmodf)
    @lock core.solver_lock begin
        retained = Set{NetworkModification}([_BASE_NETWORK])
        for entry in keep
            _retain!(retained, entry)
        end
        filter!(entry -> first(entry) in retained, get_woodbury_cache(vmodf))
        filter!(entry -> first(entry) == _BASE_NETWORK, get_row_caches(vmodf))
    end
    return
end

_retain!(retained::Set{NetworkModification}, mod::NetworkModification) =
    push!(retained, mod)

"""
    clear_all_caches!(vmodf::VirtualMODF)

Clear all caches including contingency registrations. After calling this function,
the `VirtualMODF` object is effectively empty and cannot be queried. Use
`clear_caches!` instead to preserve contingency registrations while freeing
computation cache memory.
"""
function clear_all_caches!(vmodf::VirtualMODF)
    core = get_core(vmodf)
    @lock core.solver_lock begin
        empty!(get_registered_contingencies(vmodf))
        empty!(get_woodbury_cache(vmodf))
        empty!(get_row_caches(vmodf))
    end
    return
end
