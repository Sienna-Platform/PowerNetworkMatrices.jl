"""
    TopologySequence(vmodf, sys, removed_by_step)

Per-step network topology on top of a factorized base network. `removed_by_step[t]` is the
set of components out of service at step `t`. Steps with the same set share one topology;
topology 0 is the base network. Sets are compared by component identity, so two distinct
components never collide even when they report the same id.

`ts[arc, t]` returns the PTDF row of `arc` at step `t`, referenced to the reference buses
with no distributed slack. Rows are cached in `vmodf`, so they persist across sequences
built on the same `vmodf`.
"""
struct TopologySequence{M <: VirtualMODF}
    vmodf::M
    sys::PSY.System
    step_topology::Vector{Int}
    removed::Vector{Vector{PSY.Component}}
    removed_branches::Vector{Base.IdSet{PSY.ACTransmission}}
    touched_arcs::Vector{Set{Tuple{Int, Int}}}
    modifications::Vector{NetworkModification}
    arcs_out::Vector{Set{Tuple{Int, Int}}}
    islands::Vector{Vector{Vector{Int}}}
    reference_islands::Vector{Set{Int}}
    contingency_components::Dict{Int, Vector{PSY.Component}}
    contingency_lock::ReentrantLock
end

function TopologySequence(
    vmodf::VirtualMODF,
    sys::PSY.System,
    removed_by_step::AbstractVector{<:AbstractSet{<:PSY.Component}},
)
    keys_by_topology =
        Dict{Base.IdSet{PSY.Component}, Int}(Base.IdSet{PSY.Component}() => 0)
    step_topology = Vector{Int}(undef, length(removed_by_step))
    removed = Vector{Vector{PSY.Component}}()
    removed_branches = Base.IdSet{PSY.ACTransmission}[]
    touched_arcs = Set{Tuple{Int, Int}}[]
    modifications = NetworkModification[]
    arcs_out = Set{Tuple{Int, Int}}[]
    for (t, components) in enumerate(removed_by_step)
        key = Base.IdSet{PSY.Component}(components)
        index = get(keys_by_topology, key, nothing)
        if isnothing(index)
            mod = NetworkModification(vmodf, sys, components)
            push!(removed, collect(PSY.Component, components))
            push!(removed_branches, _removed_branches(components))
            push!(touched_arcs, _touched_arcs(vmodf, mod))
            push!(modifications, mod)
            push!(arcs_out, _fully_out_arcs(vmodf, mod))
            index = length(modifications)
            keys_by_topology[key] = index
        end
        step_topology[t] = index
    end
    islands = Vector{Vector{Int}}[]
    reference_islands = Set{Int}[]
    for mod in vcat([_BASE_NETWORK], modifications)
        labeled, refs = _label_islands(vmodf, mod)
        push!(islands, labeled)
        push!(reference_islands, refs)
    end
    return TopologySequence(
        vmodf,
        sys,
        step_topology,
        removed,
        removed_branches,
        touched_arcs,
        modifications,
        arcs_out,
        islands,
        reference_islands,
        Dict{Int, Vector{PSY.Component}}(),
        ReentrantLock(),
    )
end

# Non-branch components are dropped: they open no arc.
function _removed_branches(components)
    branches = Base.IdSet{PSY.ACTransmission}()
    for c in components
        _push_if_branch!(branches, c)
    end
    return branches
end

# The arcs whose in-service entry can differ from the base entry: those the modification
# changes.
function _touched_arcs(vmodf::VirtualMODF, mod::NetworkModification)
    arc_ax = get_arc_axis(vmodf)
    return Set{Tuple{Int, Int}}(arc_ax[m.arc_index] for m in mod.arc_modifications)
end

# An arc is out only when every member is opened; a partly-opened parallel group still
# conducts, even when its remaining members have no DC susceptance (a purely resistive
# line). Whether the arc joins its buses in DC is the island labeling's call: it follows the
# arc's post-modification susceptance, so an arc that is not out can still leave its buses
# in different islands.
function _fully_out_arcs(vmodf::VirtualMODF, mod::NetworkModification)
    arc_ax = get_arc_axis(vmodf)
    fully_opened = _arcs_fully_opened(get_core(vmodf), _arc_modification_vector(mod))
    return Set{Tuple{Int, Int}}(
        arc_ax[m.arc_index] for
        (m, full) in zip(mod.arc_modifications, fully_opened) if full
    )
end

# The labels follow each arc's susceptance after the modification: an arc joins its buses
# when it has susceptance on the modified network, also when it has none on the base
# network. They are the Woodbury kernel's labels, so on a network the kernel accepts, a bus
# is outside the reference islands here exactly when the kernel zeroes its entries.
function _label_islands(vmodf::VirtualMODF, mod::NetworkModification)
    core = get_core(vmodf)
    bus_ax = get_bus_axis(vmodf)
    labels = _island_labels(
        core,
        _arc_modification_vector(mod),
        _post_contingency_bus_labels,
    )
    members = Dict{Int, Vector{Int}}()
    for (i, bus) in enumerate(bus_ax)
        push!(get!(Vector{Int}, members, labels[i]), bus)
    end
    by_label = sort!(collect(members); by = p -> first(last(p)))
    islands = Vector{Int}[last(p) for p in by_label]
    island_of_label = Dict{Int, Int}(first(p) => k for (k, p) in enumerate(by_label))
    reference_islands = Set{Int}(
        island_of_label[labels[position]] for position in PMC._ref_bus_positions(core)
    )
    return islands, reference_islands
end

"""
    get_topology_index(ts::TopologySequence, t::Int) -> Int

Index of the topology in effect at step `t`. Steps with the same set of removed components
share an index; `0` is the base network.
"""
get_topology_index(ts::TopologySequence, t::Int) = ts.step_topology[t]

"""
    has_network_modification(ts::TopologySequence, t::Int) -> Bool

Whether step `t` runs on a modified topology. `false` when the base network is in effect, in
which case [`get_network_modification`](@ref) throws.
"""
has_network_modification(ts::TopologySequence, t::Int) = !iszero(get_topology_index(ts, t))

"""
    get_network_modification(ts::TopologySequence, t::Int) -> NetworkModification

The [`NetworkModification`](@ref) that takes the base network to the topology at step `t`.
Throws an `ArgumentError` when the base network is in effect: check
[`has_network_modification`](@ref) first.
"""
function get_network_modification(ts::TopologySequence, t::Int)
    k = get_topology_index(ts, t)
    if iszero(k)
        throw(
            ArgumentError(
                "step $t runs on the base network and has no network modification",
            ),
        )
    end
    return ts.modifications[k]
end

# The modification of topology `k`, the empty one for the base network.
function _topology_modification(ts::TopologySequence, k::Int)
    iszero(k) && return _BASE_NETWORK
    return ts.modifications[k]
end

"""
    get_islands(ts::TopologySequence, t::Int)

Electrical islands at step `t`. Returns `(islands, reference_islands)`: `islands` holds the
bus numbers of each island and covers the retained buses of the reduced network only;
`reference_islands` holds the positions in `islands` of the islands that contain a
reference bus. Both are shared with the stored topology: treat them as read-only and copy
them before mutating.

An arc joins its buses when it has susceptance at step `t`, also when it has none on the
base network, as when the topology opens one of two members whose susceptances cancel. The
topology rows ([`get_topology_ptdf_rows`](@ref)) can still throw "zero DC susceptance" at a
step whose islands `get_islands` reports. The post-contingency rows can also throw the
reconnection error, for a contingency that reconnects a bus K cuts off.
"""
function get_islands(ts::TopologySequence, t::Int)
    k = get_topology_index(ts, t) + 1
    return ts.islands[k], ts.reference_islands[k]
end

"""
    get_islands(vmodf::VirtualMODF, net::PostContingencyNetwork)

Electrical islands of the post-contingency network `net`: its topology with the
contingency's components removed. Returns `(islands, reference_islands)` in the shape of
`get_islands(ts, t)`: `islands` holds the bus numbers of each island over the retained buses
of the reduced network, and `reference_islands` the positions in `islands` of the islands
that contain a reference bus. Each call labels the network anew; callers that query a
network repeatedly should keep the result, and treat it as read-only.

An arc joins its buses when it has susceptance on `net`, also when it has none on the base
network, as when one of two members whose susceptances cancel is out. The labels are the
Woodbury kernel's, so on a network the row queries accept, a bus lies outside the reference
islands exactly when the post-contingency rows give it no entries. The row queries
([`get_post_contingency_ptdf_rows`](@ref)) can still throw "zero DC susceptance", or the
reconnection error for a contingency that reconnects a bus K cuts off, on a network
`get_islands` labels.
"""
get_islands(vmodf::VirtualMODF, net::PostContingencyNetwork) =
    _label_islands(vmodf, net.post_contingency)

"""
    is_arc_out(ts::TopologySequence, arc::Tuple{Int, Int}, t::Int) -> Bool

Whether every member of `arc` is out of service at step `t`, so the arc has no entry
(see [`get_in_service_entry`](@ref)).

"Out" counts members, not susceptance: an arc whose remaining members have no DC susceptance,
such as a purely resistive line, is not out, yet it no longer joins its buses in DC. Whether
two buses are joined at step `t` comes from [`get_islands`](@ref).

A query on the reverse of a stored arc resolves to the stored key. Throws an
`ArgumentError` when no reduction map holds `arc` or its reverse.
"""
is_arc_out(ts::TopologySequence, arc::Tuple{Int, Int}, t::Int) =
    _is_key_out(ts, first(_resolve_arc_entry(get_network_reduction_data(ts.vmodf), arc)), t)

"""
    is_arc_out(vmodf::VirtualMODF, net::PostContingencyNetwork, arc::Tuple{Int, Int}) -> Bool

Whether every member of `arc` is out on the post-contingency network `net`, out on its
topology or removed by the contingency. A query on the reverse of a stored arc, an added
arc's included, resolves to the stored key. Throws an `ArgumentError` when no reduction map
holds `arc` or its reverse. Each call resolves the network's out arcs anew.
"""
function is_arc_out(vmodf::VirtualMODF, net::PostContingencyNetwork, arc::Tuple{Int, Int})
    key, _ = _resolve_arc_entry(get_network_reduction_data(vmodf), arc)
    return key in _fully_out_arcs(vmodf, net.post_contingency)
end

# `key` is a stored key, as `_resolve_arc_entry` returns it.
function _is_key_out(ts::TopologySequence, key::Tuple{Int, Int}, t::Int)
    k = get_topology_index(ts, t)
    iszero(k) && return false
    return key in ts.arcs_out[k]
end

"""
    get_in_service_members(ts::TopologySequence, arc::Tuple{Int, Int}, t::Int) -> Vector{PSY.ACTransmission}

The members of the parallel group `arc` that are in service at step `t`: those that
[`is_open_after_outage`](@ref) reports closed with the step's out branches tripped. A member
chain that loses part of a parallel segment without opening is rebuilt from its remaining
members, as in [`get_in_service_entry`](@ref). A query on the reverse of the group's arc
resolves to the group. Returns an empty vector when `arc` is not a parallel group in the
network reduction data, and throws an `ArgumentError` when no reduction map holds `arc` or
its reverse.
"""
function get_in_service_members(ts::TopologySequence, arc::Tuple{Int, Int}, t::Int)
    _, entry = _resolve_arc_entry(get_network_reduction_data(ts.vmodf), arc)
    return _in_service_members_at(entry, _removed_at(ts, t))
end

_in_service_members_at(::PSY.ACTransmission, ::AbstractSet{PSY.ACTransmission}) =
    PSY.ACTransmission[]
_in_service_members_at(
    bp::AbstractBranchesParallel,
    removed::AbstractSet{PSY.ACTransmission},
) = _in_service_members(bp, removed)

# The branches out of service at step `t`, compared by identity.
function _removed_at(ts::TopologySequence, t::Int)
    k = get_topology_index(ts, t)
    iszero(k) && return Base.IdSet{PSY.ACTransmission}()
    return ts.removed_branches[k]
end

_in_service_members(
    bp::AbstractBranchesParallel,
    removed::AbstractSet{PSY.ACTransmission},
) = PSY.ACTransmission[
    _in_service_member(m, removed) for m in bp if !is_open_after_outage(m, removed)
]

# A member the outage does not reach keeps its identity.
function _in_service_member(
    member::PSY.ACTransmission,
    removed::AbstractSet{PSY.ACTransmission},
)
    _outage_reaches(member, removed) || return member
    return _entry_after_outage(member, removed)
end

"""
    get_in_service_entry(ts::TopologySequence, arc::Tuple{Int, Int}, t::Int) -> PSY.ACTransmission

The branch entry conducting on `arc` at step `t`. Throws an `ArgumentError` when the arc is
out: check [`is_arc_out`](@ref) first. Returns the arc's reduction entry when none of its
members is out. Otherwise returns the member
still in service, a parallel group of the members still in service framed on the original
group's arc, or the Ward equivalent filed on the arc when it is all that remains. A series
chain, or a group member, that loses part of a parallel segment without opening is rebuilt
from its remaining members, as [`NetworkModification`](@ref) rebuilds it. A query on the
reverse of a stored arc resolves to the stored key. Throws an `ArgumentError` when no
reduction map holds `arc` or its reverse.
"""
function get_in_service_entry(ts::TopologySequence, arc::Tuple{Int, Int}, t::Int)
    nr = get_network_reduction_data(ts.vmodf)
    key, entry = _resolve_arc_entry(nr, arc)
    if _is_key_out(ts, key, t)
        throw(ArgumentError("arc $arc is out of service at step $t and has no entry"))
    end
    return _in_service_entry_at(ts, nr, key, entry, t)
end

# The entry conducting at step `t` on the stored key `key` whose reduction entry is `entry`,
# for an arc that is not out at `t`. Inlined so that an untouched arc does not allocate.
@inline function _in_service_entry_at(
    ts::TopologySequence,
    nr::NetworkReductionData,
    key::Tuple{Int, Int},
    entry::PSY.ACTransmission,
    t::Int,
)
    k = get_topology_index(ts, t)
    iszero(k) && return entry
    key in ts.touched_arcs[k] || return entry
    return _in_service_entry(entry, nr, key, ts.removed_branches[k])
end

# Whether the outage trips any leaf of `entry`; an entry it does not reach keeps its
# identity.
_outage_reaches(entry::PSY.ACTransmission, removed::AbstractSet{PSY.ACTransmission}) =
    is_open_after_outage(entry, removed)
_outage_reaches(
    aggregate::AbstractReductionAggregate,
    removed::AbstractSet{PSY.ACTransmission},
) = any(member -> _outage_reaches(member, removed), aggregate)

function _in_service_entry(
    entry::PSY.ACTransmission,
    nr::NetworkReductionData,
    arc::Tuple{Int, Int},
    removed::AbstractSet{PSY.ACTransmission},
)
    _outage_reaches(entry, removed) || return entry
    is_open_after_outage(entry, removed) && return get_added_arc_impedance_map(nr)[arc]
    return _entry_after_outage(entry, removed)
end

function _in_service_entry(
    bp::AbstractBranchesParallel,
    nr::NetworkReductionData,
    arc::Tuple{Int, Int},
    removed::AbstractSet{PSY.ACTransmission},
)
    _outage_reaches(bp, removed) || return bp
    return _remaining_group(
        () -> get_added_arc_impedance_map(nr)[arc],
        identity,
        _in_service_members(bp, removed),
        get_arc_tuple(bp),
    )
end

"""
    get_arc_shift_injection(ts::TopologySequence, arc::Tuple{Int, Int}, t::Int) -> Float64

The DC phase-shift injection `b·α` of `arc` at step `t`, in system base and in `arc`'s
frame: the value [`arc_dc_shift_injection`](@ref) returns on a network holding only the
arc's in-service members. Zero when the arc is out. Throws an `ArgumentError` when no
reduction map holds `arc` or its reverse.
"""
function get_arc_shift_injection(
    ts::TopologySequence,
    arc::Tuple{Int, Int},
    t::Int,
)::Float64
    nr = get_network_reduction_data(ts.vmodf)
    key, entry = _resolve_arc_entry(nr, arc)
    _is_key_out(ts, key, t) && return 0.0
    return _shift_injection(nr, arc, entry, _in_service_entry_at(ts, nr, key, entry, t))
end

"""
    get_arc_shift_injection(ts::TopologySequence, arc::Tuple{Int, Int}, entry) -> Float64

The DC phase-shift injection `b·α` of `arc` when `entry`, as
[`get_in_service_entry`](@ref) returns it for some step, conducts on it.
Lets a caller that already resolved the entry skip resolving it again.
"""
function get_arc_shift_injection(
    ts::TopologySequence,
    arc::Tuple{Int, Int},
    entry::PSY.ACTransmission,
)::Float64
    nr = get_network_reduction_data(ts.vmodf)
    _, reduction_entry = _resolve_arc_entry(nr, arc)
    return _shift_injection(nr, arc, reduction_entry, entry)
end

# `b·α` on `arc` when `entry` conducts on it; `reduction_entry` is the arc's reduction entry.
function _shift_injection(
    nr::NetworkReductionData,
    arc::Tuple{Int, Int},
    reduction_entry::PSY.ACTransmission,
    entry::PSY.ACTransmission,
)::Float64
    entry === reduction_entry && return arc_dc_shift_injection(nr, arc)
    return _entry_shift_injection(entry, nr, arc)
end

# `b·α` of an entry that is not registered on `arc`; its own arc tuple sets the orientation.
function _entry_shift_injection(
    entry::PSY.ACTransmission,
    nr::NetworkReductionData,
    arc::Tuple{Int, Int},
)::Float64
    α = _segment_phase_shift(entry, nr)
    iszero(α) && return 0.0
    return _orient_to_arc(_checked_shift_injection(entry, nr, α, arc), entry, nr, arc)
end

# Injections add across members, so a group's is their sum; the members' susceptances can
# cancel, which rules out the group's equivalent angle times its summed susceptance.
function _entry_shift_injection(
    bp::AbstractBranchesParallel,
    nr::NetworkReductionData,
    arc::Tuple{Int, Int},
)::Float64
    injection = sum(member -> _member_shift_injection(bp, nr, member), bp)
    return _orient_to_arc(injection, bp, nr, arc)
end

function _orient_to_arc(
    injection::Float64,
    entry::PSY.ACTransmission,
    nr::NetworkReductionData,
    arc::Tuple{Int, Int},
)
    get_arc_tuple(entry, nr) == (arc[2], arc[1]) && return -injection
    return injection
end

function Base.getindex(ts::TopologySequence, arc::Tuple{Int, Int}, t::Int)
    has_network_modification(ts, t) || return get_ptdf_row(ts.vmodf, arc)
    return ts.vmodf[arc, get_network_modification(ts, t)]
end

"""
    get_topology_ptdf_rows(
        ts::TopologySequence,
        arc::Tuple{Int, Int},
        topologies = 0:length(ts.modifications),
    ) -> Vector

The PTDF rows of `arc` on each topology in `topologies` (indices as returned by
[`get_topology_index`](@ref), `0` the base network; by default every topology of the
sequence, `0` through the number of distinct non-base topologies), from one solve of
the arc's base column. `rows[k] == ts[arc, t]`, bit for bit, for every step `t` on
topology `topologies[k]`. Rows are cached in the sequence's
[`VirtualMODF`](@ref) as `ts[arc, t]` caches them; see
[`get_post_modification_ptdf_rows`](@ref).
"""
function get_topology_ptdf_rows(
    ts::TopologySequence,
    arc::Tuple{Int, Int},
    topologies::AbstractVector{Int} = 0:length(ts.modifications),
)
    mods = NetworkModification[_topology_modification(ts, k) for k in topologies]
    return get_post_modification_ptdf_rows(ts.vmodf, arc, mods)
end

# The components of `ctg_components` still in service on topology `k`.
function _remaining_contingency_components(ts::TopologySequence, k::Int, ctg_components)
    iszero(k) && return collect(PSY.Component, ctg_components)
    already_out = Base.IdSet{PSY.Component}(ts.removed[k])
    return PSY.Component[c for c in ctg_components if !(c in already_out)]
end

# The modification that takes the base network to topology `k` with `remaining`, the
# contingency's components still in service on `k`, also out, both resolved together. Throws
# when `remaining` is empty.
function _post_contingency_modification(ts::TopologySequence, k::Int, remaining)
    isempty(remaining) && throw(
        ArgumentError(
            "Every component of the contingency is already out on topology $k, so it has \
            no post-contingency modification.",
        ),
    )
    iszero(k) && return NetworkModification(ts.vmodf, ts.sys, remaining)
    return NetworkModification(ts.vmodf, ts.sys, vcat(ts.removed[k], remaining))
end

"""
    has_post_contingency_network(ts::TopologySequence, t::Int, contingency_id::Int) -> Bool

Whether the `PSY.Outage` with IS id `contingency_id` has a post-contingency network at step
`t`: some of its available associated components are still in service on the topology in
effect at `t`. When every one of them is already out, the contingency changes nothing at
`t` and [`get_post_contingency_network`](@ref) throws.
"""
function has_post_contingency_network(ts::TopologySequence, t::Int, contingency_id::Int)
    k = get_topology_index(ts, t)
    components = _contingency_components(ts, contingency_id)
    return !isempty(_remaining_contingency_components(ts, k, components))
end

"""
    get_post_contingency_network(ts::TopologySequence, t::Int, contingency_id::Int) -> PostContingencyNetwork

The [`PostContingencyNetwork`](@ref) of the `PSY.Outage` with IS id
`contingency_id` on the topology in effect at step `t`. The outage's available associated
components are resolved through the sequence's system on the sequence's first query for
the outage and reused for every later step, and those already out at `t` are dropped.
Throws an `ArgumentError` when none remain, since the contingency then changes nothing; see
[`has_post_contingency_network`](@ref).

Steps on the same topology return equal networks, but each call builds the network K ∪ c
anew through the system, where K is the topology at step `t` (the base network with the
components scheduled out at that step) and c is the outage. Callers that need the networks
of many steps loop over the distinct topologies, as [`get_topology_index`](@ref) numbers
them, and reuse each network for every step on it.
"""
function get_post_contingency_network(ts::TopologySequence, t::Int, contingency_id::Int)
    k = get_topology_index(ts, t)
    components = _contingency_components(ts, contingency_id)
    remaining = _remaining_contingency_components(ts, k, components)
    isempty(remaining) && throw(
        ArgumentError(
            "The contingency $contingency_id has no post-contingency network at step \
            $t: every component of it is already out. Check \
            has_post_contingency_network first.",
        ),
    )
    post = _post_contingency_modification(ts, k, remaining)
    return PostContingencyNetwork(_topology_modification(ts, k), post, contingency_id)
end

function _contingency_components(ts::TopologySequence, contingency_id::Int)
    return lock(ts.contingency_lock) do
        get!(ts.contingency_components, contingency_id) do
            closed_switches =
                get_closed_switches(get_reductions(get_network_reduction_data(ts.vmodf)))
            attribute = PSY.get_supplemental_attribute(ts.sys, contingency_id)
            _outage_components(ts.sys, attribute, closed_switches)
        end
    end
end

_outage_components(sys::PSY.System, outage::PSY.Outage, closed_switches::Set{String}) =
    PSY.Component[
        c for c in PSY.get_associated_components(sys, outage) if
        _in_network_candidate(c, closed_switches)
    ]

_outage_components(::PSY.System, attribute, ::Set{String}) = throw(
    ArgumentError(
        "Supplemental attribute $(IS.get_id(attribute)) is a $(typeof(attribute)), not a \
        PSY.Outage.",
    ),
)

"""
    PostContingencyNetwork(vmodf::VirtualMODF, contingency_id::Int)

The [`PostContingencyNetwork`](@ref) of the contingency registered in `vmodf` under
`contingency_id`, on the base topology: `topology` is the empty modification, and
`post_contingency` and `contingency_change` are the registered modification. Throws when no
contingency is registered under `contingency_id`.
"""
function PostContingencyNetwork(vmodf::VirtualMODF, contingency_id::Int)
    mod = @lock get_core(vmodf).solver_lock _resolve_modification(vmodf, contingency_id)
    return PostContingencyNetwork(_BASE_NETWORK, mod, contingency_id)
end
