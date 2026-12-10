# Compared as magnitudes: delta_b is a change in |b| (-|b| for a full outage), but
# _ba_arc_susceptance is signed, so a signed test would call a full outage of a
# negative-reactance arc (3W star leg, series compensation) partial. Consumers that need the
# signed change recover it from BA: the Woodbury kernel multiplies by the arc's sign
# (`_arc_susceptance_sign`), and Ybus deltas scale by `delta_b / |b_arc|`.
_is_full_outage(delta_b::Float64, b_arc::Float64) =
    isapprox(abs(delta_b), abs(b_arc); atol = YBUS_DELTA_TOL, rtol = sqrt(eps(Float32)))

# Negated Pi-model entries: the delta that cancels the arc's contribution (full outage).
_negated_pi_model(entries::NTuple{4, <:Complex})::NTuple{4, YBUS_ELTYPE} =
    map(e -> YBUS_ELTYPE(-e), entries)

# Scaled Pi-model entries: the delta for a partial susceptance change on a direct arc.
_scaled_pi_model(entries::NTuple{4, <:Complex}, scale::Float64)::NTuple{4, YBUS_ELTYPE} =
    map(e -> YBUS_ELTYPE(scale * e), entries)

"""
    _member_outage_ybus_delta(bp, nr, component) -> NTuple{4, YBUS_ELTYPE}

π-model Ybus delta for tripping `component`, a specific member of the parallel group `bp`,
resolved by object identity. Anti-parallel members are swapped into the group's key frame,
mirroring `ybus_branch_entries(bp, nr)`.
"""
function _member_outage_ybus_delta(
    bp::AbstractBranchesParallel,
    nr::NetworkReductionData,
    component::PSY.ACTransmission,
)::NTuple{4, YBUS_ELTYPE}
    # `===` relies on `ThreeWindingTransformerCircuit` being an immutable wrapper over the
    # parent's stored circuit, so reconstructed wrappers stay egal; if that changes,
    # membership must key on `{parent, winding_number}` instead.
    if !any(br === component for br in bp.branches)
        error(
            "Component $(get_name(component)) is not a member of the parallel group " *
            "$(get_name(bp)); cannot compute its outage delta.",
        )
    end
    entries = ybus_branch_entries(component, nr)
    if get_arc_tuple(component, nr) != get_arc_tuple(bp, nr)
        entries = (entries[4], entries[3], entries[2], entries[1])
    end
    return _negated_pi_model(entries)
end

"""
    _outaged_group_member(bp, branch) -> PSY.ACTransmission

The member of bp carrying branch: branch itself, or the grouped degree-two chain whose
leaves include it.
"""
function _outaged_group_member(
    bp::AbstractBranchesParallel,
    branch::PSY.ACTransmission,
)::PSY.ACTransmission
    for member in bp
        _has_leaf(member, branch) && return member
    end
    return error(
        "$(typeof(branch)) $(get_name(branch)) is filed on the arc of parallel group " *
        "$(get_name(bp)) but no member of the group carries it.",
    )
end

# Direct arc: full outage negates the Pi-model; otherwise scale it by `delta_b / b_arc`.
# `b_arc` must be what BA holds for the arc: `delta_b` comes from BA, which already
# substituted `min_x_eps` and, for a symmetric arc, read the corrected Ybus entry. Component
# values here make the two sides disagree and scale a full outage instead of negating it.
function _direct_arc_ybus_delta(
    br::PSY.ACTransmission,
    nr::NetworkReductionData,
    delta_b::Float64,
)::NTuple{4, YBUS_ELTYPE}
    entries = ybus_branch_entries(br, nr)
    b_arc = _ba_arc_susceptance(entries, br, nr)
    if _is_full_outage(delta_b, b_arc)
        return _negated_pi_model(entries)
    end
    # `delta_b` is a magnitude-space change, so the fraction is taken against `|b_arc|`.
    return _scaled_pi_model(entries, delta_b / abs(b_arc))
end

# A circuit is in or out: cancel the whole Pi-model, and reject a partial Δb so DC and AC
# describe one contingency.
function _direct_arc_ybus_delta(
    tr::ThreeWindingTransformerCircuit,
    nr::NetworkReductionData,
    delta_b::Float64,
)::NTuple{4, YBUS_ELTYPE}
    entries = ybus_branch_entries(tr, nr)
    b_arc = _ba_arc_susceptance(entries, tr, nr)
    if !_is_full_outage(delta_b, b_arc)
        throw(
            UnsupportedOutageError(
                "Partial Ybus delta is not supported on the three-winding transformer " *
                "star-leg arc $(get_arc_tuple(tr, nr)) of $(get_name(tr)): a circuit is " *
                "either in service or out. Δb=$(delta_b), arc b=$(b_arc).",
            ),
        )
    end
    return _negated_pi_model(entries)
end

# Parallel group: full outage negates the equivalent; a partial outage needs the tripped
# member's identity (see `_member_outage_ybus_delta`) — value-matching susceptances picks
# the wrong member when two members share a susceptance.
function _parallel_arc_ybus_delta(
    bp::AbstractBranchesParallel,
    nr::NetworkReductionData,
    delta_b::Float64,
)::NTuple{4, YBUS_ELTYPE}
    entries = ybus_branch_entries(bp, nr)
    b_arc = _ba_arc_susceptance(entries, bp, nr)
    if _is_full_outage(delta_b, b_arc)
        return _negated_pi_model(entries)
    end
    error(
        "Partial outage on parallel group $(get_name(bp)) requires the tripped " *
        "component's identity; construct the modification from the branch component " *
        "instead of the arc tuple. Δb=$(delta_b), group b=$(b_arc).",
    )
end

# Series-reduced arc with known tripped components: the two-port of the chain that stays in
# service minus the two-port of the chain.
function _series_remaining_ybus_delta(
    series_chain::BranchesSeries,
    remaining::BranchesSeries,
    nr::NetworkReductionData,
)::NTuple{4, YBUS_ELTYPE}
    before = ybus_branch_entries(series_chain, nr)
    after = ybus_branch_entries(remaining, nr)
    return map((a, b) -> YBUS_ELTYPE(a - b), after, before)
end

# Series-reduced arc: only full outage of the equivalent chain is supported.
function _series_arc_ybus_delta(
    series_chain::BranchesSeries,
    nr::NetworkReductionData,
    arc_tuple::Tuple{Int, Int},
    delta_b::Float64,
)::NTuple{4, YBUS_ELTYPE}
    if !_is_full_outage(delta_b, _finite_series_susceptance(series_chain, nr))
        throw(
            UnsupportedOutageError(
                "Partial Ybus delta is not supported on series-reduced arcs. " *
                "Arc $(arc_tuple), Δb=$(delta_b).",
            ),
        )
    end
    return _negated_pi_model(ybus_branch_entries(series_chain, nr))
end

# The sign of the base arc, not of the chain: a Ward equivalent can share the arc. `delta_b`
# is a change in |b|, so a signed value takes the sign that BA holds for the arc.
_arc_delta_b(nr::NetworkReductionData, arc_tuple::Tuple{Int, Int}, signed_value::Float64) =
    copysign(1.0, _ba_arc_susceptance(nr, arc_tuple)) * signed_value

# One series arc: the function resolves the tripped components of the chain together. A chain
# that is open loses its whole two-port; otherwise the chain that stays in service gives the
# new one.
function _series_arc_modification(
    nr::NetworkReductionData,
    arc_idx::Int,
    arc_tuple::Tuple{Int, Int},
    tripped::Vector{PSY.ACTransmission},
)::ArcModification
    series_chain = nr.series_branch_map[arc_tuple]
    tripped_set = Set{PSY.ACTransmission}(tripped)
    open = is_open_after_outage(series_chain, tripped_set)
    if open
        signed_delta_b = -_finite_series_susceptance(series_chain, nr)
        delta_shift = -_series_shift_injection(series_chain, nr)
        dy11, dy12, dy21, dy22 = _negated_pi_model(ybus_branch_entries(series_chain, nr))
    else
        remaining = _entry_after_outage(series_chain, tripped_set)
        signed_delta_b = _series_remaining_delta_b(series_chain, remaining, nr)
        delta_shift = _series_remaining_delta_shift_injection(series_chain, remaining, nr)
        dy11, dy12, dy21, dy22 = _series_remaining_ybus_delta(series_chain, remaining, nr)
    end
    return ArcModification(
        arc_idx,
        _arc_delta_b(nr, arc_tuple, signed_delta_b),
        delta_shift,
        dy11,
        dy12,
        dy21,
        dy22,
        Int(open),
    )
end

"""
    _compute_arc_ybus_delta(nr, arc_tuple, delta_b) -> NTuple{4, YBUS_ELTYPE}

Compute the Pi-model Ybus delta `(ΔY11, ΔY12, ΔY21, ΔY22)` for an arc modification by
dispatching to the per-map handler that owns `arc_tuple`.
"""
function _compute_arc_ybus_delta(
    nr::NetworkReductionData,
    arc_tuple::Tuple{Int, Int},
    delta_b::Float64,
)::NTuple{4, YBUS_ELTYPE}
    if haskey(nr.direct_branch_map, arc_tuple)
        return _direct_arc_ybus_delta(nr.direct_branch_map[arc_tuple], nr, delta_b)
    elseif haskey(nr.parallel_branch_map, arc_tuple)
        return _parallel_arc_ybus_delta(nr.parallel_branch_map[arc_tuple], nr, delta_b)
    elseif haskey(nr.series_branch_map, arc_tuple)
        return _series_arc_ybus_delta(
            nr.series_branch_map[arc_tuple],
            nr,
            arc_tuple,
            delta_b,
        )
    end
    error(
        "Arc $(arc_tuple) not found in any network reduction map. " *
        "Cannot compute Ybus Pi-model delta.",
    )
end

"""
    _compute_arc_ybus_delta(nr, arc_tuple, delta_b, component) -> NTuple{4, YBUS_ELTYPE}

Component-aware variant: on a parallel-map arc the tripped member is resolved by object
identity instead of susceptance value. Direct and series arcs delegate to the arc-tuple
handlers (the direct-map entry *is* the component; series arcs carry aggregate deltas).
"""
function _compute_arc_ybus_delta(
    nr::NetworkReductionData,
    arc_tuple::Tuple{Int, Int},
    delta_b::Float64,
    component::PSY.ACTransmission,
)::NTuple{4, YBUS_ELTYPE}
    if haskey(nr.parallel_branch_map, arc_tuple)
        return _member_outage_ybus_delta(
            nr.parallel_branch_map[arc_tuple],
            nr,
            component,
        )
    end
    return _compute_arc_ybus_delta(nr, arc_tuple, delta_b)
end

"""
$(TYPEDSIGNATURES)

Construct a full arc outage `NetworkModification` by bus-pair tuple.
Looks up arc susceptance from the matrix and sets `Δb = -b_arc`.
"""
function NetworkModification(mat::PowerNetworkMatrix, arc::Tuple{Int, Int})
    arc_lookup = get_arc_lookup(mat)
    arc_idx = arc_lookup[arc]
    b = _get_arc_susceptances(mat)[arc_idx]
    nr = get_network_reduction_data(mat)
    delta_b, ybus_delta_b = _arc_outage_delta_bs(nr, arc, b)
    dy11, dy12, dy21, dy22 = _compute_arc_ybus_delta(nr, arc, ybus_delta_b)
    return NetworkModification(
        "outage_$(arc[1])_$(arc[2])",
        [
            ArcModification(
                arc_idx,
                delta_b,
                -arc_dc_shift_injection(nr, arc),
                dy11,
                dy12,
                dy21,
                dy22,
                _outaged_member_count(nr, arc),
            ),
        ],
    )
end

"""
$(TYPEDSIGNATURES)

Construct a `NetworkModification` from a branch component using network
reduction reverse maps to classify the branch as direct, parallel, or series.
"""
function NetworkModification(mat::PowerNetworkMatrix, branch::PSY.ACTransmission)
    _, mods = _classify_outage_components(mat, [branch])
    return NetworkModification(get_name(branch), mods)
end

"""
$(TYPEDSIGNATURES)

Construct a `NetworkModification` from a `ThreeWindingTransformer` component.
Automatically decomposes the transformer into its three winding arcs and classifies
each one. For a partial outage (single winding trip), use a
`ThreeWindingTransformerCircuit` instead.
"""
function NetworkModification(mat::PowerNetworkMatrix, branch::PSY.ThreeWindingTransformer)
    _, mods = _classify_outage_components(mat, [branch])
    return NetworkModification(
        PSY.get_name(branch),
        mods,
        ShuntModification[],
        _3wt_real_bus_islanding(mat, mods),
    )
end

"""
    _3wt_real_bus_islanding(mat, mods) -> Bool

True if outaging the 3WT winding arcs `mods` disconnects a real (non-star) bus
from its reference. A full 3WT outage always isolates the fictitious star bus,
which is benign (it carries no injection); this flags only the case where a
load/gen-bearing terminal also disconnects. The star bus is kept in the
union-find so it connects its terminals in the baseline, but is excluded from
the component count — a higher post-outage count means a real bus was islanded.
"""
function _3wt_real_bus_islanding(mat::PowerNetworkMatrix, mods::Vector{ArcModification})
    isempty(mods) && return false
    arc_ax = get_arc_axis(mat)
    bus_lookup = get_bus_lookup(mat)
    nbus = length(get_bus_axis(mat))
    star_idx = bus_lookup[arc_ax[mods[1].arc_index][2]]
    removed = Set(m.arc_index for m in mods)

    uf_before = collect(1:nbus)
    uf_after = collect(1:nbus)
    for (e, arc) in enumerate(arc_ax)
        f = bus_lookup[arc[1]]
        t = bus_lookup[arc[2]]
        union_sets!(uf_before, f, t)
        e in removed || union_sets!(uf_after, f, t)
    end

    _count(uf) = length(Set(get_representative(uf, b) for b in 1:nbus if b != star_idx))
    return _count(uf_after) > _count(uf_before)
end

"""
$(TYPEDSIGNATURES)

Construct a `NetworkModification` that removes every component in `components` (any
iterable of PSY components). Duplicates collapse; unavailable devices are already out of
the network and are skipped silently, and other components outside the network, such as
injectors, contribute nothing. All components are resolved through the reduction maps
together: the tripped members of one parallel group are resolved jointly from the group's
two-port, and the tripped segments of one series chain from the chain's impedance sum.
Throws `IS.ConflictingInputsError` if an in-service transmission component was eliminated
by the network reduction.
"""
function NetworkModification(mat::PowerNetworkMatrix, sys::PSY.System, components)
    _validate_system_uuid(mat, sys)
    closed_switches = get_closed_switches(get_reductions(get_network_reduction_data(mat)))
    unique_components =
        unique(c for c in components if _in_network_candidate(c, closed_switches))
    isempty(unique_components) && return NetworkModification("", ArcModification[])
    acc, mods = _classify_outage_components(mat, unique_components)
    _check_all_resolved(acc, "Component set")
    return _network_modification_from_classified(mat, unique_components, "", acc, mods)
end

_in_network_candidate(device::PSY.Device, closed_switches::Set{String}) =
    _in_service(device, closed_switches)
_in_network_candidate(::PSY.Component, ::Set{String}) = true

"""
$(TYPEDSIGNATURES)

Construct a `NetworkModification` from a `PSY.Outage` supplemental attribute.
Resolves the outage's associated components through the system, classifies each by the
matrix's network reduction maps, and builds the modification.
"""
function NetworkModification(
    mat::PowerNetworkMatrix,
    sys::PSY.System,
    outage::PSY.Outage,
)
    _validate_system_uuid(mat, sys)
    all_components = collect(PSY.get_associated_components(sys, outage))
    if isempty(all_components)
        error("No valid arc or shunt modifications found for outage.")
    end
    label = string(IS.get_id(outage))
    acc, mods = _classify_outage_components(mat, all_components)
    _check_all_resolved(acc, "Outage (label=$label)")
    return _network_modification_from_classified(mat, all_components, label, acc, mods)
end

"""
Throw if an in-service transmission component was eliminated by the network reduction,
since the modification would otherwise leave it out without notice.
"""
function _check_all_resolved(acc, source::String)
    isempty(acc.unresolved) && return
    throw(
        IS.ConflictingInputsError(
            "$source references in-service transmission component(s) \
            $(join(sort(acc.unresolved), ", ")) that no network reduction map holds, \
            so the modification would silently omit them. Build with \
            VirtualMODF(sys; network_reductions = ...) or select them with \
            irreducible_components.",
        ),
    )
end

function _network_modification_from_classified(
    mat::PowerNetworkMatrix,
    components::Vector,
    fallback_label::String,
    acc,
    mods::Vector{ArcModification},
)
    if isempty(mods) && isempty(acc.shunt_mods)
        @info "No valid arc or shunt modifications found. " *
              "The components may only affect non-network elements (e.g., generators)."
    end
    if isempty(acc.component_names)
        label = fallback_label
    else
        label = join(acc.component_names, "+")
    end
    # A fully-outaged ThreeWindingTransformer isolates its star bus and may island a real
    # terminal bus; flag that on `is_islanding`.
    is_island = false
    arc_ax = get_arc_axis(mat)
    for component in components
        _is_three_winding_transformer(component) || continue
        star_num =
            PSY.get_number(PSY.get_to(PSY.get_arc(first(PSY.get_circuits(component)))))
        t3w_mods = [m for m in acc.direct_mods if arc_ax[m.arc_index][2] == star_num]
        is_island = is_island || _3wt_real_bus_islanding(mat, t3w_mods)
    end
    return NetworkModification(label, mods, acc.shunt_mods, is_island)
end

_is_three_winding_transformer(::Any) = false
_is_three_winding_transformer(::PSY.ThreeWindingTransformer) = true

# Tripped members of one parallel arc are resolved together: the group's DC susceptance is
# not the sum of its members', so the change is the group's susceptance (the value BA holds)
# before and after the trip, never a sum of per-member terms. `b_arc` is the susceptance BA
# holds for the arc, so opening every member leaves `-b_arc` exactly. The Pi-model delta is
# each tripped member's own, which is exactly linear.
function _parallel_arc_modification(
    nr::NetworkReductionData,
    arc_lookup::Dict,
    arc_tuple::Tuple{Int, Int},
    b_arc::Float64,
    tripped::Vector{PSY.ACTransmission},
)::ArcModification
    bp = nr.parallel_branch_map[arc_tuple]
    tripped_set = Set{PSY.ACTransmission}(tripped)
    resolved = PSY.ACTransmission[_outaged_group_member(bp, branch) for branch in tripped]
    reference = get_arc_tuple(bp, nr)
    # Taken in the group's own order, so the floating-point sums below do not depend on the
    # order the components arrive in, and a member tripped twice counts once.
    touched_members = PSY.ACTransmission[m for m in bp if m in resolved]
    remaining = PSY.ACTransmission[m for m in bp if !(m in resolved)]
    delta_shift = -sum(_member_shift_injection(bp, nr, m) for m in touched_members)
    delta_y = zeros(ComplexF64, 4)
    opened = 0
    for member in touched_members
        if is_open_after_outage(member, tripped_set)
            opened += 1
            delta_y .+= _member_outage_ybus_delta(bp, nr, member)
            continue
        end
        # The member stays partly in service: a chain that lost one member of a parallel
        # segment. The arc keeps the member's new two-port and shift injection.
        after = _entry_after_outage(member, tripped_set)
        push!(remaining, after)
        delta_shift +=
            _finite_series_susceptance(after, nr) *
            _oriented_member_phase_shift(after, bp, nr)
        delta_y .+=
            _subset_two_port((after,), reference, nr) .-
            _subset_two_port((member,), reference, nr)
    end
    # Signed relative to the base arc, the frame `delta_b` lives in: on a series-compensated
    # group with negative net susceptance the kernel's `sign(b_e) · Δ|b|` then lands on the
    # signed remainder.
    b_remaining = _arc_delta_b(
        nr,
        arc_tuple,
        _remaining_arc_susceptance(nr, bp, remaining, arc_tuple),
    )
    delta_b = b_remaining - b_arc
    return ArcModification(
        arc_lookup[arc_tuple],
        delta_b,
        delta_shift,
        YBUS_ELTYPE(delta_y[1]),
        YBUS_ELTYPE(delta_y[2]),
        YBUS_ELTYPE(delta_y[3]),
        YBUS_ELTYPE(delta_y[4]),
        opened,
    )
end

# The susceptance BA would hold for `arc_tuple` with only `remaining` group members, and any
# Ward equivalent filed on the arc, in service: BA's own rule applied to the remaining group.
function _remaining_arc_susceptance(
    nr::NetworkReductionData,
    bp::AbstractBranchesParallel,
    remaining::Vector{PSY.ACTransmission},
    arc_tuple::Tuple{Int, Int},
)::Float64
    added = get(get_added_arc_impedance_map(nr), arc_tuple, nothing)
    return _remaining_group(
        () -> _added_arc_susceptance(nr, arc_tuple),
        entry -> _ba_entry_susceptance(entry, added, nr),
        remaining,
        get_arc_tuple(bp),
    )
end

# A parallel group once only its `remaining` members conduct: `on_empty()` when none does,
# else `on_entry` of the lone member or of a group of the rest framed on `arc_key`.
function _remaining_group(
    on_empty,
    on_entry,
    remaining::Vector{PSY.ACTransmission},
    arc_key::Tuple{Int, Int},
)
    isempty(remaining) && return on_empty()
    length(remaining) == 1 && return on_entry(only(remaining))
    return on_entry(_build_chain_merge_group(remaining, arc_key))
end

# Susceptance BA holds for the Ward equivalent filed on `arc_tuple` alone; zero when none.
function _added_arc_susceptance(nr::NetworkReductionData, arc_tuple::Tuple{Int, Int})
    added = get(get_added_arc_impedance_map(nr), arc_tuple, nothing)
    isnothing(added) && return 0.0
    return _ba_arc_susceptance(
        ybus_branch_entries(added, nr),
        _finite_series_susceptance(added, nr),
    )
end

# For opening every physical member of `arc_tuple` (BA susceptance `b_arc`): the change in the
# arc's BA susceptance, and the change the Ybus handlers compare with the members' own
# two-port. They differ only when a Ward equivalent shares the arc: it keeps conducting, so
# only the members' own share leaves.
function _arc_outage_delta_bs(
    nr::NetworkReductionData,
    arc_tuple::Tuple{Int, Int},
    b_arc::Float64,
)::Tuple{Float64, Float64}
    added_map = get_added_arc_impedance_map(nr)
    haskey(added_map, arc_tuple) || return (-b_arc, -b_arc)
    _, entry = _resolve_arc_entry(nr, arc_tuple)
    entry === added_map[arc_tuple] && return (-b_arc, -b_arc)
    own = _ba_arc_susceptance(entry, nr)
    # `b_arc` is the magnitude BA holds; the kernel applies the sign of the signed arc sum, so
    # the Ward remainder takes that sign, as in `_parallel_arc_modification`.
    b_ward =
        copysign(1.0, _ba_arc_susceptance(nr, arc_tuple)) *
        _added_arc_susceptance(nr, arc_tuple)
    return (b_ward - b_arc, -own)
end

struct _OutageAccumulator
    direct_mods::Vector{ArcModification}
    parallel_components_by_arc::Dict{Int, Vector{PSY.ACTransmission}}
    parallel_arc_tuples::Dict{Int, Tuple{Int, Int}}
    series_components_by_arc::Dict{Int, Vector{PSY.ACTransmission}}
    series_arc_tuples::Dict{Int, Tuple{Int, Int}}
    shunt_mods::Vector{ShuntModification}
    component_names::Vector{String}
    unresolved::Vector{String}
end

_OutageAccumulator() = _OutageAccumulator(
    ArcModification[],
    Dict{Int, Vector{PSY.ACTransmission}}(),
    Dict{Int, Tuple{Int, Int}}(),
    Dict{Int, Vector{PSY.ACTransmission}}(),
    Dict{Int, Tuple{Int, Int}}(),
    ShuntModification[],
    String[],
    String[],
)

# Classify `components`, then compute each series arc's Δb once with all its tripped
# components grouped. Returns the accumulator and the combined arc modifications.
function _classify_outage_components(mat::PowerNetworkMatrix, components)
    holds_components(get_branch_catalog(mat)) || error(
        "The matrix was restored from a factor file and has no components, so it cannot " *
        "classify a branch outage. Use `NetworkModification(table, type, name)` with a " *
        "`BranchOutageTable`.",
    )
    nr = get_network_reduction_data(mat)
    arc_lookup = get_arc_lookup(mat)
    arc_sus = _get_arc_susceptances(mat)
    bus_lookup = get_bus_lookup(mat)
    acc = _OutageAccumulator()
    for component in components
        _classify_outage_component!(nr, arc_lookup, arc_sus, bus_lookup, component, acc)
    end
    parallel_mods = ArcModification[
        _parallel_arc_modification(
            nr,
            arc_lookup,
            acc.parallel_arc_tuples[arc_idx],
            arc_sus[arc_idx],
            tripped,
        )
        for (arc_idx, tripped) in acc.parallel_components_by_arc
    ]
    series_mods = ArcModification[]
    for (arc_idx, tripped) in acc.series_components_by_arc
        arc_tuple = acc.series_arc_tuples[arc_idx]
        push!(series_mods, _series_arc_modification(nr, arc_idx, arc_tuple, tripped))
    end
    return acc, vcat(acc.direct_mods, parallel_mods, series_mods)
end

# Whether `component` is in the network the reductions act on: available, and for a switch
# also closed, by its status or as one of `closed_switches` (see `get_closed_switches`).
_in_service(component, ::Set{String}) = PSY.get_available(component)
_in_service(switch::PSY.DiscreteControlledACBranch, closed_switches::Set{String}) =
    _in_ybus(switch, closed_switches)

"""
    _classify_outage_component!(nr, arc_lookup, arc_sus, bus_lookup, component, acc) -> nothing

Classify a single outage component via multiple dispatch into the `_OutageAccumulator`.
ACTransmission branches are classified into direct/parallel/series arc modifications. Shunt
components produce diagonal admittance changes. Unsupported component types are skipped.
"""
function _classify_outage_component!(
    nr::NetworkReductionData,
    arc_lookup::Dict,
    arc_susceptances::Vector{Float64},
    ::Dict{Int, Int},
    component::PSY.ACTransmission,
    acc::_OutageAccumulator,
)
    tag, arc_tuple = _resolve_branch_arc(nr, component)

    if tag === :direct
        arc_idx = arc_lookup[arc_tuple]
        b_arc = arc_susceptances[arc_idx]
        delta_shift = -arc_dc_shift_injection(nr, arc_tuple)
        delta_b, ybus_delta_b = _arc_outage_delta_bs(nr, arc_tuple, b_arc)
        dy11, dy12, dy21, dy22 =
            _compute_arc_ybus_delta(nr, arc_tuple, ybus_delta_b, component)
        push!(
            acc.direct_mods,
            ArcModification(arc_idx, delta_b, delta_shift, dy11, dy12, dy21, dy22, 1),
        )
    elseif tag === :parallel
        arc_idx = arc_lookup[arc_tuple]
        if !haskey(acc.parallel_components_by_arc, arc_idx)
            acc.parallel_components_by_arc[arc_idx] = PSY.ACTransmission[]
            acc.parallel_arc_tuples[arc_idx] = arc_tuple
        end
        push!(acc.parallel_components_by_arc[arc_idx], component)
    elseif tag === :series
        arc_idx = arc_lookup[arc_tuple]
        if !haskey(acc.series_components_by_arc, arc_idx)
            acc.series_components_by_arc[arc_idx] = PSY.ACTransmission[]
            acc.series_arc_tuples[arc_idx] = arc_tuple
        end
        push!(acc.series_components_by_arc[arc_idx], component)
    else
        @info "Branch $(get_name(component)) not found in any reduction map. " *
              "The component may have been eliminated by a radial reduction."
        _in_service(component, get_closed_switches(get_reductions(nr))) &&
            push!(acc.unresolved, get_name(component))
        return
    end
    push!(acc.component_names, get_name(component))
    return
end

function _classify_outage_component!(
    nr::NetworkReductionData,
    ::Dict,
    ::Vector{Float64},
    bus_lookup::Dict{Int, Int},
    component::Union{PSY.FixedAdmittance, PSY.SwitchedAdmittance},
    acc::_OutageAccumulator,
)
    bus_ix = get_bus_index(component, bus_lookup, nr)
    Y = PSY.get_Y(component)
    push!(acc.shunt_mods, ShuntModification(bus_ix, YBUS_ELTYPE(-Y)))
    push!(acc.component_names, PSY.get_name(component))
    return
end

function _classify_outage_component!(
    nr::NetworkReductionData,
    ::Dict,
    ::Vector{Float64},
    bus_lookup::Dict{Int, Int},
    component::Union{PSY.StandardLoad, PSY.InterruptibleStandardLoad},
    acc::_OutageAccumulator,
)
    bus_ix = get_bus_index(component, bus_lookup, nr)
    Y = _constant_impedance_admittance(component)
    push!(acc.shunt_mods, ShuntModification(bus_ix, YBUS_ELTYPE(-Y)))
    push!(acc.component_names, PSY.get_name(component))
    return
end

function _classify_outage_component!(
    ::NetworkReductionData,
    ::Dict,
    ::Vector{Float64},
    ::Dict{Int, Int},
    component::PSY.Component,
    ::_OutageAccumulator,
)
    @info "Component $(PSY.get_name(component)) ($(typeof(component))) " *
          "is not supported for outage classification. Skipping."
    return
end

function _classify_outage_component!(
    nr::NetworkReductionData,
    arc_lookup::Dict,
    arc_susceptances::Vector{Float64},
    bus_lookup::Dict{Int, Int},
    component::PSY.ThreeWindingTransformer,
    acc::_OutageAccumulator,
)
    # An unavailable parent transformer is already out of service, so it cannot be
    # outaged; skip it regardless of the per-winding availability flags. This mirrors
    # the parent-then-winding gating used when building the Ybus.
    if !PSY.get_available(component)
        return
    end
    for (winding_num, circuit) in enumerate(PSY.get_circuits(component))
        winding = ThreeWindingTransformerCircuit(component, circuit, winding_num)
        if !get_equivalent_available(winding)
            continue
        end
        _classify_outage_component!(
            nr, arc_lookup, arc_susceptances, bus_lookup, winding, acc,
        )
    end
    return
end

# --- Accumulation helpers for Ybus deltas ---

function _accumulate_arc_delta!(
    I::Vector{Int},
    J::Vector{Int},
    V::Vector{YBUS_ELTYPE},
    fb_ix::Int,
    tb_ix::Int,
    delta_y11::YBUS_ELTYPE,
    delta_y12::YBUS_ELTYPE,
    delta_y21::YBUS_ELTYPE,
    delta_y22::YBUS_ELTYPE,
)
    push!(I, fb_ix, fb_ix, tb_ix, tb_ix)
    push!(J, fb_ix, tb_ix, fb_ix, tb_ix)
    push!(V, delta_y11, delta_y12, delta_y21, delta_y22)
    return
end

# --- Bridge from NetworkModification to Ybus domain ---

"""
    compute_ybus_delta(ybus::Ybus, mod::NetworkModification) -> SparseMatrixCSC{YBUS_ELTYPE, Int}

Compute the sparse ΔYbus matrix from a canonical `NetworkModification`.
Combines arc modifications (branch outages producing Pi-model deltas) and
shunt modifications (diagonal admittance changes) into a single sparse delta.

This is the bridge between the DC sensitivity path (`NetworkModification`) and the
AC admittance path (`Ybus`). The `NetworkModification` is the canonical representation;
this function converts it to the Ybus domain.
"""
function compute_ybus_delta(
    ybus::Ybus,
    mod::NetworkModification,
)::SparseArrays.SparseMatrixCSC{YBUS_ELTYPE, Int}
    bus_lookup = get_bus_lookup(ybus)
    nr = get_network_reduction_data(ybus)
    n = length(bus_lookup)
    arc_ax = get_arc_axis(nr)

    I = Vector{Int}()
    J = Vector{Int}()
    V = Vector{YBUS_ELTYPE}()
    expected = 4 * length(mod.arc_modifications) + length(mod.shunt_modifications)
    sizehint!(I, expected)
    sizehint!(J, expected)
    sizehint!(V, expected)

    for arc_mod in mod.arc_modifications
        arc_tuple = arc_ax[arc_mod.arc_index]
        fb_ix = bus_lookup[arc_tuple[1]]
        tb_ix = bus_lookup[arc_tuple[2]]
        _accumulate_arc_delta!(
            I,
            J,
            V,
            fb_ix,
            tb_ix,
            arc_mod.delta_y11,
            arc_mod.delta_y12,
            arc_mod.delta_y21,
            arc_mod.delta_y22,
        )
    end

    for smod in mod.shunt_modifications
        push!(I, smod.bus_index)
        push!(J, smod.bus_index)
        push!(V, smod.delta_y)
    end

    return SparseArrays.sparse(I, J, V, n, n)
end

"""
    apply_ybus_modification(ybus::Ybus, mod::NetworkModification) -> SparseMatrixCSC

Apply a canonical NetworkModification to a Ybus, returning the modified sparse matrix.
Convenience wrapper around `compute_ybus_delta`. The off-diagonals of a bus pair left with no
arc member in service are dropped, matching the exact zeros
[`apply_ybus_modification!`](@ref) writes there.
"""
function apply_ybus_modification(ybus::Ybus, mod::NetworkModification)
    Y = ybus.data + compute_ybus_delta(ybus, mod)
    arc_ax = get_arc_axis(ybus)
    bus_lookup = get_bus_lookup(ybus)
    live = _live_members_after(ybus, mod)
    for (k, m) in enumerate(mod.arc_modifications)
        _is_dead_pair(ybus, mod, live, k) || continue
        arc = arc_ax[m.arc_index]
        f_ix = bus_lookup[arc[1]]
        t_ix = bus_lookup[arc[2]]
        Y[f_ix, t_ix] = zero(YBUS_ELTYPE)
        Y[t_ix, f_ix] = zero(YBUS_ELTYPE)
    end
    return SparseArrays.dropzeros!(Y)
end

# Members of each modified arc still in service after `mod`, in `mod.arc_modifications` order.
function _live_members_after(ybus::Ybus, mod::NetworkModification)
    live = Vector{Int}(undef, length(mod.arc_modifications))
    for (k, m) in enumerate(mod.arc_modifications)
        live[k] = ybus.arc_live_members[m.arc_index] - m.opened
        if live[k] < 0
            error(
                "The modification opens $(m.opened) member(s) of arc $(m.arc_index), which " *
                "has $(ybus.arc_live_members[m.arc_index]) in service.",
            )
        end
    end
    return live
end

# True when modified arc `k` has no member left and no anti-parallel twin keeps its bus pair
# coupled: the pair's two off-diagonals hold nothing but Float32 residue.
function _is_dead_pair(
    ybus::Ybus,
    mod::NetworkModification,
    live::Vector{Int},
    k::Int,
)
    iszero(live[k]) || return false
    arc = get_arc_axis(ybus)[mod.arc_modifications[k].arc_index]
    twin = (arc[2], arc[1])
    twin_ix = get(get_arc_lookup(ybus), twin, 0)
    if iszero(twin_ix)
        return true
    end
    for (j, m) in enumerate(mod.arc_modifications)
        m.arc_index == twin_ix && return iszero(live[j])
    end
    return iszero(ybus.arc_live_members[twin_ix])
end

# Each modified arc's remaining share of its base BA susceptance after `mod`, in the order of
# `mod.arc_modifications` (one per arc). `delta_b` is a magnitude-space change against the base
# susceptance, so sequential member trips add their fractions. A lossy group's susceptance is
# not the sum of its members', so the fractions of a fully tripped group need not reach zero;
# the member count decides that instead.
function _arc_susceptance_scales(
    ybus::Ybus,
    mod::NetworkModification,
    live::Vector{Int},
)
    nr = get_network_reduction_data(ybus)
    arc_ax = get_arc_axis(ybus)
    scales = Vector{Float64}(undef, length(mod.arc_modifications))
    for (k, m) in enumerate(mod.arc_modifications)
        if iszero(live[k])
            scales[k] = 0.0
            continue
        end
        scale = ybus.arc_susceptance_scale[m.arc_index]
        b = _ba_arc_susceptance(nr, arc_ax[m.arc_index])
        if iszero(b)
            # Exact zero is `_ba_arc_susceptance`'s "no DC coupling"; BA scales any other b.
            scales[k] = scale
        else
            scales[k] = scale + m.delta_b / abs(b)
        end
    end
    return scales
end

# Position of the stored entry (i, j) in `nonzeros(A)`. Row indices are sorted within a column
# in a canonical SparseMatrixCSC, so a binary search over the column finds it.
function _stored_index(A::SparseArrays.SparseMatrixCSC, i::Int, j::Int)
    rows = SparseArrays.rowvals(A)
    r = SparseArrays.nzrange(A, j)
    p = searchsortedfirst(view(rows, r), i)
    if p > length(r) || rows[r[p]] != i
        error(
            "Entry ($i, $j) is not stored in the matrix; an in-place network modification " *
            "must stay inside the base sparsity pattern. Ybus construction drops an entry " *
            "whose branch admittances cancel exactly; use `apply_ybus_modification` for " *
            "a modification that touches one.",
        )
    end
    return r[p]
end

# Positions in `nonzeros(Y)` of every bus-admittance entry `mod` touches, with the matching
# deltas: four per arc modification, then one per shunt modification. Positions can repeat
# where arcs share a bus.
function _ybus_entries(
    Y::SparseArrays.SparseMatrixCSC,
    bus_lookup::Dict{Int, Int},
    arc_ax::Vector{Tuple{Int, Int}},
    mod::NetworkModification,
)
    n = 4 * length(mod.arc_modifications) + length(mod.shunt_modifications)
    positions = Vector{Int}(undef, n)
    deltas = Vector{YBUS_ELTYPE}(undef, n)
    k = 0
    for m in mod.arc_modifications
        arc = arc_ax[m.arc_index]
        f_ix = bus_lookup[arc[1]]
        t_ix = bus_lookup[arc[2]]
        positions[k + 1] = _stored_index(Y, f_ix, f_ix)
        positions[k + 2] = _stored_index(Y, f_ix, t_ix)
        positions[k + 3] = _stored_index(Y, t_ix, f_ix)
        positions[k + 4] = _stored_index(Y, t_ix, t_ix)
        deltas[(k + 1):(k + 4)] .= (m.delta_y11, m.delta_y12, m.delta_y21, m.delta_y22)
        k += 4
    end
    for s in mod.shunt_modifications
        k += 1
        positions[k] = _stored_index(Y, s.bus_index, s.bus_index)
        deltas[k] = s.delta_y
    end
    return positions, deltas
end

_arc_row_entries(::Nothing, bus_lookup, arc_ax, mod::NetworkModification, row_deltas) =
    (Int[], YBUS_ELTYPE[])

# Positions in `nonzeros(mat.data)` of the from- and to-bus entries in each modified arc's row,
# two per arc modification, with the deltas `row_deltas(m)` assigns them.
function _arc_row_entries(
    mat::ArcAdmittanceMatrix,
    bus_lookup::Dict{Int, Int},
    arc_ax::Vector{Tuple{Int, Int}},
    mod::NetworkModification,
    row_deltas::F,
) where {F}
    arc_lookup = get_arc_lookup(mat)
    positions = Vector{Int}(undef, 2 * length(mod.arc_modifications))
    deltas = Vector{YBUS_ELTYPE}(undef, length(positions))
    for (n, m) in enumerate(mod.arc_modifications)
        arc = arc_ax[m.arc_index]
        row = get(arc_lookup, arc, 0)
        if iszero(row)
            error("Arc $(arc) is not present in the arc-admittance matrix.")
        end
        positions[2n - 1] = _stored_index(mat.data, row, bus_lookup[arc[1]])
        positions[2n] = _stored_index(mat.data, row, bus_lookup[arc[2]])
        deltas[2n - 1], deltas[2n] = row_deltas(m)
    end
    return positions, deltas
end

_from_to_deltas(m::ArcModification) = (m.delta_y11, m.delta_y12)
_to_from_deltas(m::ArcModification) = (m.delta_y21, m.delta_y22)

# Every entry `mod` touches in `ybus`'s bus matrix and both arc admittance matrices, resolved
# before anything is written so a missing entry leaves `ybus` unchanged.
function _modified_entries(
    ybus::Ybus,
    bus_lookup::Dict{Int, Int},
    mod::NetworkModification,
)
    arc_ax = get_arc_axis(ybus)
    return (
        _ybus_entries(ybus.data, bus_lookup, arc_ax, mod),
        _arc_row_entries(
            ybus.arc_admittance_from_to, bus_lookup, arc_ax, mod, _from_to_deltas,
        ),
        _arc_row_entries(
            ybus.arc_admittance_to_from, bus_lookup, arc_ax, mod, _to_from_deltas,
        ),
    )
end

# Repeated positions are summed in input order before the one add, which is how `sparse`
# combines duplicates, so the result matches the out-of-place `ybus.data + delta` bit for bit.
function _add_deltas!(
    A::SparseArrays.SparseMatrixCSC,
    (positions, deltas)::Tuple{Vector{Int}, Vector{YBUS_ELTYPE}},
)
    nz = SparseArrays.nonzeros(A)
    order = sortperm(positions; alg = Base.Sort.MergeSort)
    k = 1
    while k <= length(order)
        p = positions[order[k]]
        delta = deltas[order[k]]
        k += 1
        while k <= length(order) && positions[order[k]] == p
            delta += deltas[order[k]]
            k += 1
        end
        nz[p] += delta
    end
    return
end

_add_deltas!(::Nothing, ::Tuple{Vector{Int}, Vector{YBUS_ELTYPE}}) = nothing
_add_deltas!(A::ArcAdmittanceMatrix, entries::Tuple{Vector{Int}, Vector{YBUS_ELTYPE}}) =
    _add_deltas!(A.data, entries)

function _copy_entries!(
    dst::SparseArrays.SparseMatrixCSC,
    (dst_positions, _)::Tuple{Vector{Int}, Vector{YBUS_ELTYPE}},
    src::SparseArrays.SparseMatrixCSC,
    (src_positions, _)::Tuple{Vector{Int}, Vector{YBUS_ELTYPE}},
)
    dst_nz = SparseArrays.nonzeros(dst)
    src_nz = SparseArrays.nonzeros(src)
    for k in eachindex(dst_positions, src_positions)
        dst_nz[dst_positions[k]] = src_nz[src_positions[k]]
    end
    return
end

_copy_entries!(::Nothing, dst_entries, ::Nothing, src_entries) = nothing
_copy_entries!(
    dst::ArcAdmittanceMatrix,
    dst_entries,
    src::ArcAdmittanceMatrix,
    src_entries,
) =
    _copy_entries!(dst.data, dst_entries, src.data, src_entries)

_check_arc_admittance_presence(::Nothing, ::Nothing) = nothing
_check_arc_admittance_presence(::ArcAdmittanceMatrix, ::ArcAdmittanceMatrix) = nothing
_check_arc_admittance_presence(work, base) = error(
    "Only one of the working and base Ybus carries arc-admittance matrices. " *
    "Cannot restore an in-place modification across different structures.",
)

"""
    apply_ybus_modification!(ybus::Ybus, mod::NetworkModification)

Add `mod`'s arc and shunt admittance deltas into `ybus` in place: the bus admittance matrix and,
when present, both arc admittance matrices. The stored pattern is left untouched, so a
factorization's symbolic analysis stays valid, and an entry the out-of-place
[`apply_ybus_modification`](@ref) would drop stays stored as a zero. Otherwise the result
matches it value for value. Undo exactly with [`restore_ybus_modification!`](@ref).

Once every member of an arc is out of service, its arc admittance rows and DC susceptance are
set to exact zeros, and so are its bus-pair off-diagonals unless an anti-parallel arc on the
same buses is still in service; connectivity checks on `ybus.data` then see the removal. No
other entry is rounded to zero, so a live branch beside a much stiffer tripped one keeps its
admittance to Float32 accuracy. Opening more members than an arc has in service raises.

Every position is resolved before anything is written: a delta on an entry outside the pattern
raises an error and leaves `ybus` unchanged. Ybus construction drops an entry whose branch
admittances cancel exactly, so a modification touching one must use the out-of-place form.

Each modified arc's DC susceptance is tracked too, so [`BA_Matrix`](@ref), and the
`ABA_Matrix`, `PTDF` and `VirtualPTDF` built from it, reflect the modification; a
modification that islands part of the network makes `BA_Matrix(ybus)` raise instead. The
topology is not updated: `adjacency_data`, the subnetwork axes, the network reduction data,
`IncidenceMatrix`, `AdjacencyMatrix` and `find_subnetworks(ybus)` still describe the
unmodified network; check the connectivity of a modified Ybus with
`find_subnetworks(ybus.data, get_bus_axis(ybus))`.
"""
function apply_ybus_modification!(ybus::Ybus, mod::NetworkModification)
    ybus_entries, from_to_entries, to_from_entries =
        _modified_entries(ybus, get_bus_lookup(ybus), mod)
    live = _live_members_after(ybus, mod)
    scales = _arc_susceptance_scales(ybus, mod, live)
    _add_deltas!(ybus.data, ybus_entries)
    _add_deltas!(ybus.arc_admittance_from_to, from_to_entries)
    _add_deltas!(ybus.arc_admittance_to_from, to_from_entries)
    Y_nz = SparseArrays.nonzeros(ybus.data)
    y_positions, _ = ybus_entries
    for k in eachindex(mod.arc_modifications)
        if _is_dead_pair(ybus, mod, live, k)
            Y_nz[y_positions[4k - 2]] = zero(YBUS_ELTYPE)
            Y_nz[y_positions[4k - 1]] = zero(YBUS_ELTYPE)
        end
        if iszero(live[k])
            _zero_arc_rows!(ybus.arc_admittance_from_to, from_to_entries, k)
            _zero_arc_rows!(ybus.arc_admittance_to_from, to_from_entries, k)
        end
    end
    for (k, m) in enumerate(mod.arc_modifications)
        ybus.arc_susceptance_scale[m.arc_index] = scales[k]
        ybus.arc_live_members[m.arc_index] = live[k]
    end
    return
end

_zero_arc_rows!(::Nothing, entries, k::Int) = nothing

function _zero_arc_rows!(
    A::ArcAdmittanceMatrix,
    (positions, _)::Tuple{Vector{Int}, Vector{YBUS_ELTYPE}},
    k::Int,
)
    nz = SparseArrays.nonzeros(A.data)
    nz[positions[2k - 1]] = zero(YBUS_ELTYPE)
    nz[positions[2k]] = zero(YBUS_ELTYPE)
    return
end

"""
    restore_ybus_modification!(ybus::Ybus, base::Ybus, mod::NetworkModification)

Copy `base`'s values back into exactly the entries [`apply_ybus_modification!`](@ref) wrote for
`mod`. Exact: no floating-point drift accumulates across repeated apply/restore cycles. `base`
must have `ybus`'s bus and arc axes, and every entry is looked up by `(row, column)` in each matrix
separately, so a base that does not store an entry raises an error rather than supplying a
value from the wrong position. All entries are resolved before any is written, so an error
leaves `ybus` unchanged; a missing or extra pair of arc admittance matrices also raises one.
"""
function restore_ybus_modification!(
    ybus::Ybus,
    base::Ybus,
    mod::NetworkModification,
)
    bus_ax = get_bus_axis(ybus)
    base_bus_ax = get_bus_axis(base)
    if !(bus_ax === base_bus_ax || bus_ax == base_bus_ax)
        error(
            "The two Ybus matrices have different bus axes; restore needs the base " *
            "the modification was applied against.",
        )
    end
    arc_ax = get_arc_axis(ybus)
    base_arc_ax = get_arc_axis(base)
    if !(arc_ax === base_arc_ax || arc_ax == base_arc_ax)
        error(
            "The two Ybus matrices have different arc axes; restore needs the base " *
            "the modification was applied against.",
        )
    end
    _check_arc_admittance_presence(ybus.arc_admittance_from_to, base.arc_admittance_from_to)
    _check_arc_admittance_presence(ybus.arc_admittance_to_from, base.arc_admittance_to_from)
    bus_lookup = get_bus_lookup(ybus)
    work_y, work_from_to, work_to_from = _modified_entries(ybus, bus_lookup, mod)
    base_y, base_from_to, base_to_from = _modified_entries(base, bus_lookup, mod)

    _copy_entries!(ybus.data, work_y, base.data, base_y)
    _copy_entries!(
        ybus.arc_admittance_from_to, work_from_to,
        base.arc_admittance_from_to, base_from_to,
    )
    _copy_entries!(
        ybus.arc_admittance_to_from, work_to_from,
        base.arc_admittance_to_from, base_to_from,
    )
    for m in mod.arc_modifications
        ybus.arc_susceptance_scale[m.arc_index] = base.arc_susceptance_scale[m.arc_index]
        ybus.arc_live_members[m.arc_index] = base.arc_live_members[m.arc_index]
    end
    return
end
