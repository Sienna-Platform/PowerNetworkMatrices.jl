"""
    ContingencyStageCache

The caches of the contingency stage K → K ∪ c for post-contingency networks on topologies
other than the base network (a step's topology K is `net.topology`, the base network with the
components scheduled out at that step, and c is the contingency), and the base solves their contingency-stage factors share. The
Woodbury factors and rows of changes from the base network, those of topologies and of
contingencies on the base topology, live beside it in the caller's caches, a
`Dict{NetworkModification, WoodburyFactors}` and a
`Dict{NetworkModification, RowCache{RowCacheValue}}`, which the functions on a
`ContingencyStageCache` take as arguments.

Every function on a `ContingencyStageCache` requires the caller to hold the `solver_lock` of
the `FactorCore` the cache serves; the lock guards the cache and the caller's caches together.

# Fields
- `contingency_factor_cache::Dict{PostContingencyNetwork, WoodburyFactors}`:
        Contingency-stage Woodbury factors of each post-contingency network on a topology
        other than the base network. A contingency that changes arcs both inside and outside
        the islands holding a reference bus of a topology that islands the network has its
        factors stored under its narrowed network, the contingency without its arcs outside
        those islands. Those on the base network live in the caller's factor cache, under
        their contingency change.
- `network_row_caches::Dict{PostContingencyNetwork, RowCache{RowCacheValue}}`:
        One `RowCache` per post-contingency network on a topology other than the base
        network; those on the base network use the caller's row caches.
- `base_solve_cache::Dict{Tuple{Int, Int}, Vector{Float64}}`:
        Base solves `B⁻¹(e_p − e_q)` keyed by the bus-position pair `(p, q)`, `p < q`,
        shared by every network's contingency-stage factors.
- `base_solve_last_use::Dict{Tuple{Int, Int}, Int}`:
        For each key of `base_solve_cache`, the value of `base_solve_clock` at its last
        lookup.
- `base_solve_clock::Int`:
        Count of base-solve cache lookups and insertions; it orders `base_solve_last_use`.
- `base_solve_bytes::Int`:
        Bytes of one base solve, a vector of one entry per bus.
- `max_base_solve_cache_bytes::Int`:
        Bound on the bytes held by `base_solve_cache`; the least recently used base solves
        are evicted to keep `base_solve_cache` within it.
- `base_solve_hits::Int`, `base_solve_misses::Int`:
        Lookups of `base_solve_cache` served from it and solved, since the last
        [`clear_caches!`](@ref).
"""
mutable struct ContingencyStageCache
    const contingency_factor_cache::Dict{PostContingencyNetwork, WoodburyFactors}
    const network_row_caches::Dict{PostContingencyNetwork, RowCache{RowCacheValue}}
    const base_solve_cache::Dict{Tuple{Int, Int}, Vector{Float64}}
    const base_solve_last_use::Dict{Tuple{Int, Int}, Int}
    base_solve_clock::Int
    const base_solve_bytes::Int
    const max_base_solve_cache_bytes::Int
    base_solve_hits::Int
    base_solve_misses::Int
end

"""
    ContingencyStageCache(max_base_solve_cache_bytes::Int, n_bus::Int) -> ContingencyStageCache

Empty caches whose base solves, `n_bus` entries each, are bounded by
`max_base_solve_cache_bytes`. A bound of zero caches no base solve; a negative bound throws
an `ArgumentError`.
"""
function ContingencyStageCache(max_base_solve_cache_bytes::Int, n_bus::Int)
    if max_base_solve_cache_bytes < 0
        throw(
            ArgumentError(
                "max_base_solve_cache_bytes must not be negative, got $max_base_solve_cache_bytes",
            ),
        )
    end
    base_solve_bytes = n_bus * sizeof(Float64)
    return ContingencyStageCache(
        Dict{PostContingencyNetwork, WoodburyFactors}(),
        Dict{PostContingencyNetwork, RowCache{RowCacheValue}}(),
        Dict{Tuple{Int, Int}, Vector{Float64}}(),
        Dict{Tuple{Int, Int}, Int}(),
        0,
        base_solve_bytes,
        max_base_solve_cache_bytes,
        0,
        0,
    )
end

get_contingency_factor_cache(c::ContingencyStageCache) = c.contingency_factor_cache
get_network_row_caches(c::ContingencyStageCache) = c.network_row_caches
get_base_solve_cache(c::ContingencyStageCache) = c.base_solve_cache
get_base_solve_last_use(c::ContingencyStageCache) = c.base_solve_last_use
get_base_solve_bytes(c::ContingencyStageCache) = c.base_solve_bytes
get_max_base_solve_cache_bytes(c::ContingencyStageCache) = c.max_base_solve_cache_bytes

# --- Base-solve cache ---

"""
    _cached_base_solve!(cache::ContingencyStageCache, core::FactorCore, p, q) -> Vector{Float64}

The base solve `B⁻¹(e_a − e_b)` for `(a, b) = (min(p, q), max(p, q))` in full-bus space,
from the base-solve cache or solved on `core` and cached on a miss. For `p > q` this is
`−B⁻¹(e_p − e_q)`; the caller negates it. The returned vector is the cached one and must not
be mutated. Inserting evicts the least recently used base solves to keep the cache within
`max_base_solve_cache_bytes`; when no base solve fits in it, the base solve is returned
without being cached. The caller holds `core.solver_lock`.
"""
function _cached_base_solve!(cache::ContingencyStageCache, core::FactorCore, p::Int, q::Int)
    key = (min(p, q), max(p, q))
    base_solve = get(get_base_solve_cache(cache), key, nothing)
    if !isnothing(base_solve)
        cache.base_solve_hits += 1
        _touch_base_solve!(cache, key)
        return base_solve
    end
    cache.base_solve_misses += 1
    base_solve = with_solver(
        core.K,
        core.work_ba_col,
        core.temp_data,
        core.solver_lock,
    ) do K_solver, work_ba_col, temp_data
        lin_solve = _solve_node_pair!(
            K_solver,
            work_ba_col,
            core.bus_to_valid_idx,
            key[1],
            key[2],
            1.0,
        )
        return _gather_to_buses!(
            Vector{Float64}(undef, length(temp_data)),
            core.valid_ix,
            lin_solve,
        )
    end
    _insert_base_solve!(cache, key, base_solve)
    return base_solve
end

function _insert_base_solve!(
    cache::ContingencyStageCache,
    key::Tuple{Int, Int},
    base_solve::Vector{Float64},
)
    max_solves = fld(get_max_base_solve_cache_bytes(cache), get_base_solve_bytes(cache))
    iszero(max_solves) && return
    solves = get_base_solve_cache(cache)
    last_use = get_base_solve_last_use(cache)
    while length(solves) >= max_solves
        oldest = _least_recently_used(last_use)
        delete!(last_use, oldest)
        delete!(solves, oldest)
    end
    solves[key] = base_solve
    _touch_base_solve!(cache, key)
    return
end

function _touch_base_solve!(cache::ContingencyStageCache, key::Tuple{Int, Int})
    cache.base_solve_clock += 1
    get_base_solve_last_use(cache)[key] = cache.base_solve_clock
    return
end

# Eviction follows a miss, so this linear scan costs far less than the sparse solve before it.
function _least_recently_used(last_use::Dict{Tuple{Int, Int}, Int})
    oldest = (0, 0)
    oldest_use = typemax(Int)
    for (key, use) in last_use
        if use < oldest_use
            oldest = key
            oldest_use = use
        end
    end
    return oldest
end

# --- Factors and rows of changes from the base network ---

"""
    _factors_from_base!(woodbury_cache, core, mod) -> WoodburyFactors

The Woodbury factors of `mod` on the base network, from `woodbury_cache` or computed on
`core` and cached on a miss. The caller holds `core.solver_lock`; the solves re-enter it.
"""
function _factors_from_base!(
    woodbury_cache::Dict{NetworkModification, WoodburyFactors},
    core::FactorCore,
    mod::NetworkModification,
)::WoodburyFactors
    # The do-block form: the three-argument `get!` evaluates its default eagerly, which would
    # run the solves on every hit.
    return get!(woodbury_cache, mod) do
        _compute_woodbury_factors(core, _arc_modification_vector(mod))
    end
end

# Plan of monitored arc `m`'s row under `mod`, from the base network. The modification's
# factors are cached even when this row is the zero row, since its other rows need them. The
# base network needs no correction, so it has no factors.
function _modification_row_plan(
    woodbury_cache::Dict{NetworkModification, WoodburyFactors},
    core::FactorCore,
    m::Int,
    mod::NetworkModification,
)::_RowPlan
    arc_mods = _arc_modification_vector(mod)
    if mod == _BASE_NETWORK
        return _base_topology_row_plan(core, m, arc_mods, nothing)
    end
    wf = _factors_from_base!(woodbury_cache, core, mod)
    return _base_topology_row_plan(core, m, arc_mods, wf)
end

# A row cache for one network's rows: one bus-long row per monitored arc.
function _network_row_cache(core::FactorCore, max_cache_size_bytes::Int)
    return RowCache(
        max_cache_size_bytes,
        Set{Int}(),
        length(get_bus_axis(core)) * sizeof(Float64),
        length(get_arc_axis(core)),
    )
end

# --- Post-contingency rows ---

# `net`'s rows live, on the base topology, in the caller's row cache of its contingency
# change; otherwise in the network's own row cache. The result is `_EMPTY_ROW_CACHE` when
# `net` has no row cache, and is only read.
function _post_contingency_row_cache(
    cache::ContingencyStageCache,
    row_caches::Dict{NetworkModification, RowCache{RowCacheValue}},
    net::PostContingencyNetwork,
)::RowCache{RowCacheValue}
    _on_base_topology(net) &&
        return get(row_caches, net.contingency_change, _EMPTY_ROW_CACHE)
    return get(get_network_row_caches(cache), net, _EMPTY_ROW_CACHE)
end

# `net`'s row cache, created on a miss.
function _post_contingency_row_cache!(
    cache::ContingencyStageCache,
    row_caches::Dict{NetworkModification, RowCache{RowCacheValue}},
    core::FactorCore,
    max_cache_size_bytes::Int,
    net::PostContingencyNetwork,
)
    new_cache = () -> _network_row_cache(core, max_cache_size_bytes)
    _on_base_topology(net) && return get!(new_cache, row_caches, net.contingency_change)
    return get!(new_cache, get_network_row_caches(cache), net)
end

"""
    _arcs_outside_reference_islands(core, topology_wf, net) -> Tuple{Set{Int}, Int}

On the step's topology K (`net.topology`, the base network with the components scheduled out
at that step) when its factors island the network, the arcs whose susceptance the contingency
changes that lie outside the islands of K holding a reference bus, and the number of arcs
whose susceptance it changes. An arc outside those islands joins only buses K cut off: taking
it out changes no row of an arc inside those islands, and rows of arcs outside them are zero.
Arcs with no susceptance change never enter the Woodbury update. Arcs are placed by their
ends, so an arc with no susceptance, whose BA column is empty, is placed by the incidence
matrix.
"""
function _arcs_outside_reference_islands(
    core::FactorCore,
    topology_wf::WoodburyFactors,
    net::PostContingencyNetwork,
)::Tuple{Set{Int}, Int}
    outside = Set{Int}()
    n_changed = 0
    labels = topology_wf.bus_island_labels
    reference = topology_wf.reference_labels
    for mod in net.contingency_change.arc_modifications
        iszero(mod.delta_b) && continue
        n_changed += 1
        # K's factors carry no island labels when every bus is in an island holding a
        # reference bus.
        isempty(labels) && continue
        e = mod.arc_index
        any(b -> labels[b] in reference, _arc_ends(core, e)) || push!(outside, e)
    end
    return outside, n_changed
end

# `net` with each arc in `arcs` as K leaves it: the post-contingency modification takes K's
# entry for the arc, or none, and the contingency change is derived again from it.
function _without_arcs(net::PostContingencyNetwork, arcs::Set{Int})
    post = net.post_contingency
    topology_mods = _arc_modification_vector(net.topology)
    arc_mods = ArcModification[]
    for m in post.arc_modifications
        if !(m.arc_index in arcs)
            push!(arc_mods, m)
            continue
        end
        at_k = _arc_modification_at(topology_mods, m.arc_index)
        isnothing(at_k) || push!(arc_mods, at_k)
    end
    narrowed = NetworkModification(
        post.label,
        arc_mods,
        _shunt_modification_vector(post),
        post.is_islanding,
    )
    return PostContingencyNetwork(net.topology, narrowed, net.contingency_id)
end

# Plan of monitored arc `m`'s row on a network when the contingency changes no arc of the
# islands of its topology K holding a reference bus: zero for an arc outside those islands,
# else K's row. `topology` takes the base network to K, whose factors are `topology_wf`.
function _unchanged_topology_row_plan(
    core::FactorCore,
    arc_sus::Vector{Float64},
    m::Int,
    topology::NetworkModification,
    topology_wf::WoodburyFactors,
)::_RowPlan
    _outside_reference_islands(core, topology_wf, m) && return _RowPlan(_ZERO_ROW)
    b_topology =
        _post_modification_susceptance(arc_sus, m, _arc_modification_vector(topology))
    return _RowPlan(_CORRECTED_ROW, topology_wf, b_topology)
end

# The contingency-stage factors of `net` on its topology K, whose factors are `topology_wf`,
# from `cache` or built from the cached base solves and cached on a miss. The caller holds
# `core.solver_lock`.
function _cached_contingency_stage_factors!(
    cache::ContingencyStageCache,
    core::FactorCore,
    topology_wf::WoodburyFactors,
    net::PostContingencyNetwork,
)::WoodburyFactors
    return get!(get_contingency_factor_cache(cache), net) do
        _contingency_stage_factors(
            (p, q) -> _cached_base_solve!(cache, core, p, q),
            core,
            topology_wf,
            net.topology,
            net.contingency_change,
            net.post_contingency,
        )
    end
end

"""
    _post_contingency_row_plan(cache, core, woodbury_cache, m, net, topology_factors) -> _RowPlan

Plan of monitored arc `m`'s row on `net`, resolving and caching the factors it needs: on the
base topology the plan of the contingency change from the base network; otherwise the factors
of the step's topology K (`net.topology`, the base network with the components scheduled out
at that step) in `woodbury_cache` and the contingency-stage factors in `cache`. Building K's
factors and the contingency-stage factors rejects a network the Woodbury update cannot
express, so every monitored arc's query on it throws, an out-of-service arc's included: an
arc out of service on K ∪ c takes the zero row only once the factors of its network are
built. A contingency that changes no arc of the islands of K holding a reference bus needs
only K's factors. When K islands the network and the contingency changes arcs both inside
and outside the islands holding a reference bus, the contingency-stage factors are those of
its narrowed network (see `_without_arcs`), cached under it. `topology_factors` memoizes K's
factors by object identity within one call, so networks sharing a topology object hash it
once. The caller holds `core.solver_lock`.
"""
function _post_contingency_row_plan(
    cache::ContingencyStageCache,
    core::FactorCore,
    woodbury_cache::Dict{NetworkModification, WoodburyFactors},
    m::Int,
    net::PostContingencyNetwork,
    topology_factors::IdDict{NetworkModification, WoodburyFactors},
)::_RowPlan
    _on_base_topology(net) &&
        return _modification_row_plan(woodbury_cache, core, m, net.contingency_change)
    arc_sus = core.arc_susceptances
    topology_wf = get!(topology_factors, net.topology) do
        _factors_from_base!(woodbury_cache, core, net.topology)
    end
    arc_out = _post_contingency_arc_out(arc_sus, core, m, net)
    if isempty(net.contingency_change.arc_modifications)
        arc_out && return _RowPlan(_ZERO_ROW)
        return _unchanged_topology_row_plan(core, arc_sus, m, net.topology, topology_wf)
    end
    live = net
    narrowed = false
    if topology_wf.is_islanding
        outside, n_changed = _arcs_outside_reference_islands(core, topology_wf, net)
        if !isempty(outside)
            if length(outside) == n_changed
                arc_out && return _RowPlan(_ZERO_ROW)
                return _unchanged_topology_row_plan(
                    core,
                    arc_sus,
                    m,
                    net.topology,
                    topology_wf,
                )
            end
            live = _without_arcs(net, outside)
            narrowed = true
        end
    end
    # The contingency-stage factors come before the zero row of an arc out on K ∪ c: building
    # them rejects a network the Woodbury update cannot express, so every monitored arc's
    # query on it throws, an out-of-service arc's included.
    contingency_wf = _cached_contingency_stage_factors!(cache, core, topology_wf, live)
    # The narrowed network keeps every outage of K, so the buses K cut off stay cut off.
    if narrowed && !contingency_wf.is_islanding
        error(
            "Contingency $(net.contingency_id) on topology \"$(net.topology.label)\" \
            without its arcs outside the islands holding a reference bus leaves no bus cut \
            off, though the topology cuts buses off.",
        )
    end
    arc_out && return _RowPlan(_ZERO_ROW)
    _outside_reference_islands(core, topology_wf, m) && return _RowPlan(_ZERO_ROW)
    _outside_reference_islands(core, contingency_wf, m) && return _RowPlan(_ZERO_ROW)
    b_post = _post_contingency_susceptance(arc_sus, m, live)
    # With no columns and no bus dead on K ∪ c (a bus dead on K counts), the row is K's row
    # scaled to K ∪ c. Otherwise it takes the contingency-stage row, which zeroes the dead
    # buses.
    if iszero(_woodbury_rank(contingency_wf)) && !contingency_wf.is_islanding
        return _RowPlan(_CORRECTED_ROW, topology_wf, b_post)
    end
    return _RowPlan(_CORRECTED_ROW, topology_wf, contingency_wf, b_post)
end

# Rows of monitored arc `m` on each network in `nets`, before the cutoff, from one solve of
# its base column.
function _post_contingency_rows(
    cache::ContingencyStageCache,
    core::FactorCore,
    woodbury_cache::Dict{NetworkModification, WoodburyFactors},
    m::Int,
    nets::Vector{PostContingencyNetwork},
)::Vector{Vector{Float64}}
    topology_factors = IdDict{NetworkModification, WoodburyFactors}()
    plans = [
        _post_contingency_row_plan(cache, core, woodbury_cache, m, net, topology_factors)
        for net in nets
    ]
    return _rows_from_plans(core, m, plans)
end

"""
    _post_contingency_ptdf_rows!(cache, core, woodbury_cache, row_caches, max_cache_size_bytes, m, networks) -> Vector{RowCacheValue}

The PTDF rows of monitored arc `m` on each network in `networks`, with `core`'s cutoff
applied, from at most one solve of the arc's base column. Rows are read from and written to
the row caches, `row_caches` for networks on the base topology and `cache` for the others,
whose new row caches hold `max_cache_size_bytes`. Row caches are created only once the rows
exist, so a call that throws leaves none. The caller holds `core.solver_lock` and owns the
returned copies.
"""
function _post_contingency_ptdf_rows!(
    cache::ContingencyStageCache,
    core::FactorCore,
    woodbury_cache::Dict{NetworkModification, WoodburyFactors},
    row_caches::Dict{NetworkModification, RowCache{RowCacheValue}},
    max_cache_size_bytes::Int,
    m::Int,
    networks::AbstractVector{PostContingencyNetwork},
)::Vector{RowCacheValue}
    stored = Dict{PostContingencyNetwork, RowCacheValue}()
    pending = PostContingencyNetwork[]
    for net in unique(networks)
        rc = _post_contingency_row_cache(cache, row_caches, net)
        if haskey(rc, m)
            stored[net] = rc[m]
        else
            push!(pending, net)
        end
    end
    if !isempty(pending)
        cutoff = get_cutoff(core)
        rows = _post_contingency_rows(cache, core, woodbury_cache, m, pending)
        for (net, row) in zip(pending, rows)
            value = apply_cutoff(cutoff, row)
            rc = _post_contingency_row_cache!(
                cache,
                row_caches,
                core,
                max_cache_size_bytes,
                net,
            )
            rc[m] = value
            stored[net] = value
        end
    end
    return RowCacheValue[copy(stored[net]) for net in networks]
end

# --- Cache statistics ---

_cached_bytes(row::Vector{Float64}) = sizeof(row)
_cached_bytes(row::SparseArrays.SparseVector{Float64}) =
    sizeof(SparseArrays.nonzeros(row)) + sizeof(SparseArrays.nonzeroinds(row))

_cached_bytes(basis::WoodburyBasis) =
    sizeof(basis.p) + sizeof(basis.q) + sizeof(basis.scale) + sizeof(basis.D)

_cached_bytes(wf::WoodburyFactors) =
    sizeof(wf.Z) + sizeof(wf.W_inv) + sizeof(wf.arc_indices) + sizeof(wf.delta_b) +
    sizeof(wf.arc_out) + sizeof(wf.bus_island_labels) + sizeof(wf.reference_labels) +
    _cached_bytes(wf.basis)

function _factor_statistics(factors::Dict)
    return (;
        entries = length(factors),
        bytes = sum(_cached_bytes, values(factors); init = 0),
    )
end

function _row_statistics(row_caches)
    entries = 0
    bytes = 0
    for caches in row_caches, rc in values(caches), row in values(rc.temp_cache)
        entries += 1
        bytes += _cached_bytes(row)
    end
    return (; entries, bytes)
end

"""
    cache_statistics(cache::ContingencyStageCache, woodbury_cache, row_caches) -> NamedTuple

Entries and bytes of `cache` and of the caller's caches beside it:
- `base_solves = (; entries, bytes, hits, misses)`: the base solves shared by
  contingency-stage factors, with the lookups served from the cache and solved since the last
  [`clear_caches!`](@ref);
- `base_factors = (; entries, bytes)`: `woodbury_cache`, the Woodbury factors on the base
  network of topologies and of contingencies on the base topology;
- `contingency_factors = (; entries, bytes)`: contingency-stage factors of post-contingency
  networks on other topologies;
- `rows = (; entries, bytes)`: cached PTDF rows of every network, in `row_caches` and
  `cache`.

Bytes count the arrays held, not container overhead. The caller holds the core's
`solver_lock`.
"""
function cache_statistics(
    cache::ContingencyStageCache,
    woodbury_cache::Dict{NetworkModification, WoodburyFactors},
    row_caches::Dict{NetworkModification, RowCache{RowCacheValue}},
)
    base_solves = (;
        entries = length(get_base_solve_cache(cache)),
        bytes = length(get_base_solve_cache(cache)) * get_base_solve_bytes(cache),
        hits = cache.base_solve_hits,
        misses = cache.base_solve_misses,
    )
    return (;
        base_solves,
        base_factors = _factor_statistics(woodbury_cache),
        contingency_factors = _factor_statistics(get_contingency_factor_cache(cache)),
        rows = _row_statistics((row_caches, get_network_row_caches(cache))),
    )
end

# --- Eviction ---

"""
    clear_caches!(cache::ContingencyStageCache)

Empty the contingency-stage factor, row and base-solve caches and zero the base-solve
cache's hit and miss counts. The caller holds the core's `solver_lock`.
"""
function clear_caches!(cache::ContingencyStageCache)
    _empty_network_entries!(cache)
    empty!(get_base_solve_cache(cache))
    empty!(get_base_solve_last_use(cache))
    cache.base_solve_clock = 0
    cache.base_solve_hits = 0
    cache.base_solve_misses = 0
    return
end

# Empty the contingency-stage factors and rows of every network and keep the base-solve cache
# with its hit and miss counts, so a build's contingency-stage entries end with it while the
# base solves serve the next build. The caller holds the core's `solver_lock`.
function _empty_network_entries!(cache::ContingencyStageCache)
    empty!(get_contingency_factor_cache(cache))
    empty!(get_network_row_caches(cache))
    return
end
