# Outage-protection set for VirtualMODF: buses and arcs whose loss would make an
# outaged/monitored component non-queryable in the reduced network.

# Add the buses of an outaged or monitored component. The bus rules are the
# `irreducible_components` selector rules; a component type without a rule warns and is skipped.
# An AC branch protects its buses only when the Ybus build stamps it, as for its arc.
function _accumulate_protected_buses!(
    buses::Set{Int},
    c::_IrreducibleBusRuleComponent,
    ::Set{String},
)
    _add_component_buses!(buses, c)
    return
end

function _accumulate_protected_buses!(
    buses::Set{Int},
    branch::PSY.ACTransmission,
    closed_switches::Set{String},
)
    _in_ybus(branch, closed_switches) && _add_component_buses!(buses, branch)
    return
end

function _accumulate_protected_buses!(::Set{Int}, c::PSY.Component, ::Set{String})
    @warn "Outage-monitored component $(typeof(c)) ($(PSY.get_name(c))) has no " *
          "reduction-protection rule; its bus will not be added to the protected " *
          "set and may be reduced away." maxlog = 5
    return
end

# Stale UUID -> warn and skip; everything else rethrows. Dispatched to avoid `isa`.
_warn_or_rethrow_missing_component(::ArgumentError, uuid) =
    @warn "Outage monitored component UUID $uuid not found in system; " *
          "cannot protect it from reduction."
_warn_or_rethrow_missing_component(e, uuid) = rethrow()

# Call `f(component)` for each component `outage` declares monitored; a stale UUID warns and
# is skipped.
function _foreach_monitored_component(f, sys::PSY.System, outage::PSY.Outage)
    for uuid in PSY.get_monitored_components(outage)
        local component
        try
            component = IS.get_component(sys, uuid)
        catch e
            _warn_or_rethrow_missing_component(e, uuid)
            continue
        end
        f(component)
    end
    return
end

"""
    _collect_protected_set(sys, closed_switches) -> Tuple{Set{Int}, Set{PSY.ACTransmission}}

Buses and branches to protect so every `PSY.UnplannedOutage`'s outaged and monitored
components remain queryable after reduction. The buses follow the `irreducible_components`
selector rules; the branches are the outaged and monitored AC branches, whose arcs the
zero-impedance merge never collapses when the Ybus build stamps them. An unavailable
branch, or an open switch not named in `closed_switches`, keeps no arc and protects no bus.
Computed from `sys` alone (no `Ybus` needed) so both can be folded into the reduction
inputs *before* the base `Ybus` (and its auto-applied zero-impedance reduction) is built.
Planned outages are not contingencies and protect nothing.
"""
function _collect_protected_set(sys::PSY.System, closed_switches::Set{String})
    buses = Set{Int}()
    branches = Set{PSY.ACTransmission}()
    for outage in PSY.get_supplemental_attributes(PSY.UnplannedOutage, sys)
        for component in PSY.get_associated_components(sys, outage)
            _accumulate_protected_buses!(buses, component, closed_switches)
            _push_if_branch!(branches, component)
        end
        _foreach_monitored_component(sys, outage) do c
            _accumulate_protected_buses!(buses, c, closed_switches)
            _push_if_branch!(branches, c)
        end
    end
    return buses, branches
end

"""
Branches whose outage or monitoring the MODF must be able to represent: an outaged branch
becomes an `ArcModification` on its own arc, and a monitored branch is the row a contingency
query is read from. Both need their arc to survive the reduction.

Outaged *injectors* are excluded. They register with an empty `NetworkModification`, so no
reduction can invalidate them.
"""
_push_if_branch!(branches::AbstractSet{PSY.ACTransmission}, c::PSY.ACTransmission) =
    push!(branches, c)
_push_if_branch!(::AbstractSet{PSY.ACTransmission}, ::PSY.Component) = nothing

function _contingency_relevant_branches(sys::PSY.System)
    branches = Set{PSY.ACTransmission}()
    for outage in PSY.get_supplemental_attributes(PSY.UnplannedOutage, sys)
        for component in PSY.get_associated_components(sys, outage)
            _push_if_branch!(branches, component)
        end
        _foreach_monitored_component(c -> _push_if_branch!(branches, c), sys, outage)
    end
    return branches
end

_is_ward(::WardReduction) = true
_is_ward(::NetworkReduction) = false

# A Ward reduction keeps only its study buses, so outage protection outside them protects
# nothing; the Ward contingency coverage check rejects the branch contingencies it would lose.
# `merge_map` maps each bus the zero-impedance reduction merged to the bus it merged into; a
# bus is kept when that bus is a study bus.
function _restrict_to_study_areas!(
    buses::Set{Int},
    reductions::Vector{NetworkReduction},
    merge_map::Dict{Int, Int},
)
    for ward in filter(_is_ward, reductions)
        study = Set(get_study_buses(ward))
        filter!(bus -> get(merge_map, bus, bus) in study, buses)
    end
    return buses
end

"""
Reject a `WardReduction` whose study area does not contain every branch the MODF needs.

`study_buses` *defines* the network Ward retains, unlike the radial/degree-two irreducible
set, which only exempts buses from elimination. A contingency on a branch outside it cannot
survive: the arc is gone after the reduction, and every query for that contingency resolves
to the base-case row. `merge_map` maps each bus the zero-impedance reduction merged to the
bus it merged into; a branch end counts as that bus.
"""
function _validate_ward_contingency_coverage(
    reductions::Vector{NetworkReduction},
    sys::PSY.System,
    merge_map::Dict{Int, Int},
)
    wards = filter(_is_ward, reductions)
    isempty(wards) && return
    relevant = _contingency_relevant_branches(sys)
    isempty(relevant) && return
    for ward in wards
        study = Set(get_study_buses(ward))
        outside = String[]
        for branch in relevant
            buses = Set{Int}()
            _add_arc_buses!(buses, branch)
            all(bus -> get(merge_map, bus, bus) in study, buses) ||
                push!(outside, PSY.get_name(branch))
        end
        isempty(outside) && continue
        sort!(outside)
        shown = join(first(outside, 5), ", ")
        if length(outside) > 5
            suffix = " (and $(length(outside) - 5) more)"
        else
            suffix = ""
        end
        throw(
            IS.ConflictingInputsError(
                "WardReduction retains only its study_buses, so $(length(outside)) \
                outage-monitored branch(es) lying outside that area cannot survive it and \
                their contingencies would silently resolve to the base case: $(shown)$(suffix). \
                Extend study_buses to cover them, or drop the WardReduction.",
            ),
        )
    end
    return
end
