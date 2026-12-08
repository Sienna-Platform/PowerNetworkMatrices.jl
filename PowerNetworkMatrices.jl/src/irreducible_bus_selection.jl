# Bus rules that map a component to the buses a network reduction must keep. One rule set
# serves `get_irreducible_bus_numbers` and the MODF outage protection.
_add_component_buses!(buses::Set{Int}, bus::PSY.ACBus) = _add_available_bus!(buses, bus)

_add_component_buses!(buses::Set{Int}, branch::PSY.ACTransmission) =
    _add_arc_buses!(buses, branch)

_add_component_buses!(buses::Set{Int}, hvdc::PSY.TwoTerminalHVDC) =
    _add_arc_buses!(buses, PSY.get_arc(hvdc))

function _add_component_buses!(buses::Set{Int}, injector::PSY.StaticInjection)
    PSY.get_available(injector) || return
    _add_available_bus!(buses, PSY.get_bus(injector))
    return
end

function _add_component_buses!(::Set{Int}, component::PSY.Component)
    throw(
        ArgumentError(
            "Component $(PSY.get_name(component)) of type $(typeof(component)) has no \
            irreducible-bus rule. Select buses, AC branches, two-terminal HVDC lines, or \
            static injectors.",
        ),
    )
end

function _add_available_bus!(buses::Set{Int}, bus::PSY.ACBus)
    PSY.get_available(bus) && push!(buses, PSY.get_number(bus))
    return
end

# The arcs a kept AC branch holds: its own, or each in-service winding of a three-winding
# transformer. An arc with an unavailable end bus is skipped.
_add_branch_arcs!(arcs::Set{Tuple{Int, Int}}, branch::PSY.ACTransmission) =
    _add_kept_arc!(arcs, PSY.get_arc(branch))

function _add_branch_arcs!(arcs::Set{Tuple{Int, Int}}, branch::PSY.ThreeWindingTransformer)
    for winding in PSY.get_circuits(branch)
        _in_ybus(winding) && _add_kept_arc!(arcs, PSY.get_arc(winding))
    end
    return
end

function _add_kept_arc!(arcs::Set{Tuple{Int, Int}}, arc::PSY.Arc)
    PSY.get_available(PSY.get_from(arc)) || return
    PSY.get_available(PSY.get_to(arc)) || return
    push!(arcs, (PSY.get_number(PSY.get_from(arc)), PSY.get_number(PSY.get_to(arc))))
    return
end

# Record the arcs and the id of a kept AC branch that Ybus stamps (`_in_ybus`, with the
# build's `closed_switches`). An unavailable branch, or a switch that is open and not in
# `closed_switches`, is not in the network, so it keeps no arc for the merge to respect.
function _add_kept_branch!(
    arcs::Set{Tuple{Int, Int}},
    ids::Set{Int},
    branch::PSY.ACTransmission,
    closed_switches::Set{String},
)
    _in_ybus(branch, closed_switches) || return
    _add_branch_arcs!(arcs, branch)
    push!(ids, IS.get_id(branch))
    return
end

"""
    _selected_branches(sys::PSY.System, selector::IS.ComponentSelector) -> Set{PSY.ACTransmission}

Return the available `ACTransmission` components that `selector` selects. The Ybus build
keeps the arcs of those it stamps.
"""
function _selected_branches(sys::PSY.System, selector::IS.ComponentSelector)
    branches = Set{PSY.ACTransmission}()
    for component in PSY.get_available_components(selector, sys)
        _push_if_branch!(branches, component)
    end
    return branches
end

# Terminal pairs of the selected two-terminal HVDC lines, which the zero-impedance merge keeps
# apart. Components without an HVDC rule contribute nothing; a pair with an unavailable end
# bus is skipped.
_add_hvdc_terminals!(::Set{Tuple{Int, Int}}, ::PSY.Component) = nothing

_add_hvdc_terminals!(pairs::Set{Tuple{Int, Int}}, hvdc::PSY.TwoTerminalHVDC) =
    _add_kept_arc!(pairs, PSY.get_arc(hvdc))

"""
    _kept_hvdc_terminals(sys::PSY.System, selector::IS.ComponentSelector) -> Set{Tuple{Int, Int}}

Return the `(from, to)` bus numbers of the arc of each available `TwoTerminalHVDC` that
`selector` selects.
"""
function _kept_hvdc_terminals(sys::PSY.System, selector::IS.ComponentSelector)
    pairs = Set{Tuple{Int, Int}}()
    for component in PSY.get_available_components(selector, sys)
        _add_hvdc_terminals!(pairs, component)
    end
    return pairs
end

const _IrreducibleBusRuleComponent =
    Union{PSY.ACBus, PSY.ACTransmission, PSY.TwoTerminalHVDC, PSY.StaticInjection}

"""
    get_irreducible_bus_numbers(sys::PSY.System, selector::IS.ComponentSelector) -> Set{Int}

Return the numbers of the buses that a network reduction must keep for the available
components that `selector` selects in `sys`.

The bus rule for each component type:

  - `ACBus`: the bus.
  - `ACTransmission`: the from and to buses of the arc. A `ThreeWindingTransformer` gives the
    buses of each winding arc. When the branch is in the network (available, and for a
    switch closed by its status or through `Ybus(sys; closed_switches)`), its arc is also
    kept: a reduction never merges its two ends.
  - `TwoTerminalHVDC`: the from and to buses of the arc. The zero-impedance merge also keeps
    the two terminals apart: the zero-impedance branch that would join them keeps its arc.
    The merge throws an `IS.DataFormatError` for an available HVDC line that is not
    selected and whose terminals a zero-impedance path joins.
  - `StaticInjection`: the bus of the injector.

Unavailable buses are not in the result. A component of another type gives an
`ArgumentError`.

# Examples

```julia
get_irreducible_bus_numbers(sys, make_selector(Line, "1-2"))
get_irreducible_bus_numbers(sys, make_selector(make_selector(ACBus, "bus3"), make_selector(Line)))
```
"""
function get_irreducible_bus_numbers(sys::PSY.System, selector::IS.ComponentSelector)
    buses = Set{Int}()
    for component in PSY.get_available_components(selector, sys)
        _add_component_buses!(buses, component)
    end
    return buses
end
