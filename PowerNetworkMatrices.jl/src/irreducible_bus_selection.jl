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

# Arcs of selected AC branches that a network reduction must not collapse. Components without
# an arc rule contribute nothing; an arc with an unavailable end bus is skipped.
_add_component_arcs!(::Set{Tuple{Int, Int}}, ::PSY.Component) = nothing

_add_component_arcs!(arcs::Set{Tuple{Int, Int}}, branch::PSY.ACTransmission) =
    _add_kept_arc!(arcs, PSY.get_arc(branch))

function _add_component_arcs!(
    arcs::Set{Tuple{Int, Int}},
    branch::PSY.ThreeWindingTransformer,
)
    for winding in PSY.get_circuits(branch)
        PSY.get_available(winding) && _add_kept_arc!(arcs, PSY.get_arc(winding))
    end
    return
end

function _add_kept_arc!(arcs::Set{Tuple{Int, Int}}, arc::PSY.Arc)
    PSY.get_available(PSY.get_from(arc)) || return
    PSY.get_available(PSY.get_to(arc)) || return
    push!(arcs, (PSY.get_number(PSY.get_from(arc)), PSY.get_number(PSY.get_to(arc))))
    return
end

"""
    _kept_arcs(sys::PSY.System, selector::IS.ComponentSelector) -> Set{Tuple{Int, Int}}

Return the `(from, to)` bus numbers of the arc of each available `ACTransmission` that
`selector` selects, and of each available winding of a selected `ThreeWindingTransformer`.
"""
function _kept_arcs(sys::PSY.System, selector::IS.ComponentSelector)
    arcs = Set{Tuple{Int, Int}}()
    for component in PSY.get_available_components(selector, sys)
        _add_component_arcs!(arcs, component)
    end
    return arcs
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

# ids of the selected AC branches behind the kept arcs. The zero-impedance merge reads
# them only to tell a selected jumper from a jumper beside a selected branch.
_add_kept_branch!(::Set{Int}, ::PSY.Component) = nothing
_add_kept_branch!(ids::Set{Int}, branch::PSY.ACTransmission) =
    push!(ids, IS.get_id(branch))

"""
    _kept_branches(sys::PSY.System, selector::IS.ComponentSelector) -> Set{Int}

Return the ids of the available `ACTransmission` components that `selector` selects.
"""
function _kept_branches(sys::PSY.System, selector::IS.ComponentSelector)
    ids = Set{Int}()
    for component in PSY.get_available_components(selector, sys)
        _add_kept_branch!(ids, component)
    end
    return ids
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
    buses of each winding arc. The arc itself is also kept: a reduction never merges its two
    ends.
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
