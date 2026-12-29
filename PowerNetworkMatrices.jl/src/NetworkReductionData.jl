"""
    NetworkReductionData

Mutable struct containing all data mappings and metadata for network reduction operations.
This structure tracks how buses and branches are mapped, combined, or eliminated during
network reduction algorithms.

# Fields
- `irreducible_buses::Set{Int}`: Buses that cannot be reduced
- `bus_reduction_map::Dict{Int, Set{Int}}`: Maps retained buses to sets of eliminated buses
- `reverse_bus_search_map::Dict{Int, Int}`: Maps eliminated buses to their parent buses
- `direct_branch_map::Dict{Tuple{Int, Int}, PSY.ACTransmission}`: One-to-one branch mappings, including each `ThreeWindingTransformerCircuit` on its star-point arc
- `reverse_direct_branch_map::Dict{PSY.ACTransmission, Tuple{Int, Int}}`: Reverse direct mappings
- `parallel_branch_map::Dict{Tuple{Int, Int}, AbstractBranchesParallel}`: Parallel branch combinations (homogeneous `BranchesParallel{T}` or `MixedBranchesParallel`)
- `reverse_parallel_branch_map::Dict{PSY.ACTransmission, Tuple{Int, Int}}`: Reverse parallel mappings
- `series_branch_map::Dict{Tuple{Int, Int}, BranchesSeries}`: Series branch combinations
- `reverse_series_branch_map::Dict{PSY.ACTransmission, Tuple{Int, Int}}`: Reverse series mappings
- `removed_buses::Set{Int}`: Set of buses eliminated from the network
- `removed_arcs::Set{Tuple{Int, Int}}`: Set of arcs eliminated from the network
- `merged_bus_pairs::Dict{Int, Int}`: Maps removed bus number to surviving bus number for zero-impedance branch bus merges; drives row/column summation in `_apply_reduction`
- `removed_arc_to_surviving_bus::Dict{Tuple{Int, Int}, Int}`: Maps removed arcs to the connected surviving bus number (occurs for radial reduction or Ward reduction)
- `boundary_bus_to_removed_arcs::Dict{Int, Set{Tuple{Int, Int}}}`: Maps boundary buses to the set of removed arcs connected to them
- `added_admittance_map::Dict{Int, PSY.FixedAdmittance}`: Admittances added to buses during reduction
- `added_arc_impedance_map::Dict{Tuple{Int, Int}, PSY.GenericArcImpedance}`: New arcs created during reduction
- `retained_zero_impedance_arcs::Set{Tuple{Int, Int}}`: See [`get_retained_zero_impedance_arcs`](@ref)
- `reductions::ReductionContainer`: Container tracking applied reduction algorithms
- `removed_arc_reduction::Dict{Tuple{Int, Int}, Int}`: Maps each removed arc to the code of the reduction that removed it (see `REDUCTION_CODE_ZERO_IMPEDANCE`, `REDUCTION_CODE_RADIAL`, `REDUCTION_CODE_DEGREE_TWO`, `REDUCTION_CODE_WARD`). The arc key is in the bus numbering of that step
- `removed_arc_composite::Dict{Tuple{Int, Int}, Tuple{Int, Int}}`: Maps each arc that the degree-two reduction removed to the composite arc of its chain
- `removed_branch_reduction::Dict{Tuple{Int, Int}, Tuple{Int, Int}}`: Maps each branch that a reduction removed from the branch maps to `(branch reduction code, survivor)`. The key is `(branch id, winding)`: the winding is 0 for a branch and 1 to 3 for a circuit of a three-winding transformer. The code is a `BRANCH_REDUCTION_*` value, not a `REDUCTION_CODE_*` value. The survivor is the bus number of the step that removed the branch for `BRANCH_REDUCTION_RADIAL`, and 0 for any other code
- `reduction_codes::Vector{Int}`: Codes of the reductions that changed the network, in application order
- `impedance_correction_factors::Dict{Tuple{Int, Int}, Float64}`: Series-impedance multipliers from `PSY.ImpedanceCorrectionData`, keyed by `(transformer id, winding)` where the winding is the `PSY.WindingCategory` code (`0` for a two-winding transformer). Built once by [`build_impedance_correction_factors!`](@ref); empty when the system defines no correction tables
"""
@kwdef mutable struct NetworkReductionData <:
                      IS.InfrastructureMatrices.AbstractInfrastructureNetworkReductionData
    irreducible_buses::Set{Int} = Set{Int}() # Buses that are not reduced in the network reduction
    bus_reduction_map::Dict{Int, Set{Int}} = Dict{Int, Set{Int}}() # Maps reduced bus to the set of buses it was reduced to
    reverse_bus_search_map::Dict{Int, Int} = Dict{Int, Int}()
    direct_branch_map::Dict{Tuple{Int, Int}, PSY.ACTransmission} =
        Dict{Tuple{Int, Int}, PSY.ACTransmission}()
    reverse_direct_branch_map::Dict{PSY.ACTransmission, Tuple{Int, Int}} =
        Dict{PSY.ACTransmission, Tuple{Int, Int}}()
    parallel_branch_map::Dict{Tuple{Int, Int}, AbstractBranchesParallel} =
        Dict{Tuple{Int, Int}, AbstractBranchesParallel}()
    reverse_parallel_branch_map::Dict{PSY.ACTransmission, Tuple{Int, Int}} =
        Dict{PSY.ACTransmission, Tuple{Int, Int}}()
    series_branch_map::Dict{Tuple{Int, Int}, BranchesSeries} =
        Dict{Tuple{Int, Int}, BranchesSeries}()
    reverse_series_branch_map::Dict{PSY.ACTransmission, Tuple{Int, Int}} =
        Dict{PSY.ACTransmission, Tuple{Int, Int}}()
    removed_buses::Set{Int} = Set{Int}()
    removed_arcs::Set{Tuple{Int, Int}} = Set{Tuple{Int, Int}}()
    merged_bus_pairs::Dict{Int, Int} = Dict{Int, Int}()
    removed_arc_to_surviving_bus::Dict{Tuple{Int, Int}, Int} = Dict{Tuple{Int, Int}, Int}()
    boundary_bus_to_removed_arcs::Dict{Int, Set{Tuple{Int, Int}}} =
        Dict{Int, Set{Tuple{Int, Int}}}()
    added_admittance_map::Dict{Int, PSY.FixedAdmittance} = Dict{Int, PSY.FixedAdmittance}()
    added_arc_impedance_map::Dict{Tuple{Int, Int}, PSY.GenericArcImpedance} =
        Dict{Tuple{Int, Int}, PSY.GenericArcImpedance}()
    retained_zero_impedance_arcs::Set{Tuple{Int, Int}} = Set{Tuple{Int, Int}}()
    reductions::ReductionContainer = ReductionContainer()
    impedance_correction_factors::Dict{Tuple{Int, Int}, Float64} =
        Dict{Tuple{Int, Int}, Float64}()
    removed_arc_reduction::Dict{Tuple{Int, Int}, Int} = Dict{Tuple{Int, Int}, Int}()
    removed_arc_composite::Dict{Tuple{Int, Int}, Tuple{Int, Int}} =
        Dict{Tuple{Int, Int}, Tuple{Int, Int}}()
    removed_branch_reduction::Dict{Tuple{Int, Int}, Tuple{Int, Int}} =
        Dict{Tuple{Int, Int}, Tuple{Int, Int}}()
    reduction_codes::Vector{Int} = Int[]
end

"""
    get_reduction_codes(nr::NetworkReductionData) -> Vector{Int}

Codes of the reductions that ran, in application order: 1 zero-impedance, 2 radial,
3 degree-two, 4 Ward. The list holds each radial, degree-two and Ward reduction that ran.
It holds the zero-impedance reduction only when that reduction merged a bus. A
matrix that `from_hdf5` restored has the same codes as the matrix that was written.
"""
get_reduction_codes(nr::NetworkReductionData) = nr.reduction_codes

# ZeroImpedanceBranchReduction is the only reduction that fills `merged_bus_pairs`, and it
# does not record itself in `reductions`.
function _reduction_code(nr_new::NetworkReductionData)
    isempty(nr_new.merged_bus_pairs) || return REDUCTION_CODE_ZERO_IMPEDANCE
    has_radial_reduction(nr_new.reductions) && return REDUCTION_CODE_RADIAL
    has_degree_two_reduction(nr_new.reductions) && return REDUCTION_CODE_DEGREE_TWO
    has_ward_reduction(nr_new.reductions) && return REDUCTION_CODE_WARD
    error("A network reduction step names no reduction: cannot record its code.")
end

function get_name(device::T) where {T <: PSY.ACTransmission}
    return PSY.get_name(device)
end

function _collect_leaves!(out::Vector{PSY.ACTransmission}, branch::PSY.ACTransmission)
    push!(out, branch)
    return out
end

function _collect_leaves!(
    out::Vector{PSY.ACTransmission},
    entry::AbstractReductionAggregate,
)
    for member in entry
        _collect_leaves!(out, member)
    end
    return out
end

"""
Every physical branch at the leaves of `entry`, recursing through nested aggregates.

Aggregates nest without a fixed shape, so we walk the full tree, even though depth should
typically be small: 2, 3, *maybe* 4.
"""
leaf_components(branch::PSY.ACTransmission) = PSY.ACTransmission[branch]
leaf_components(entry::AbstractReductionAggregate) =
    _collect_leaves!(PSY.ACTransmission[], entry)

# Whether `br` is a leaf of `x`, without allocating the full `leaf_components` vector.
_has_leaf(x::PSY.ACTransmission, br::PSY.ACTransmission) = x === br
_has_leaf(x::AbstractReductionAggregate, br::PSY.ACTransmission) =
    any(m -> _has_leaf(m, br), x)

_get_segment_type(::T) where {T <: PSY.ACBranch} = T
_get_segment_type(::BranchesParallel{T}) where {T <: PSY.ACTransmission} = T
_get_segment_type(::MixedBranchesParallel) = MixedBranchesParallel
# The 3W reduction maps are keyed by the parent transformer type, not `PSY.TransformerCircuit`.
_get_segment_type(::ThreeWindingTransformerCircuit) = PSY.ThreeWindingTransformer

"""
The bucket keys an entry is filed under: the type of every physical branch at its leaves, so
per-type iteration finds every entry that type participates in at any nesting depth.

Bucket keys are always PSY component types -- `_get_segment_type` maps a 3W winding to its
parent transformer type -- never a PNM aggregate wrapper.
"""
function _get_concrete_types(entry)
    return unique(DataType[_get_segment_type(leaf) for leaf in leaf_components(entry)])
end

get_irreducible_buses(rb::NetworkReductionData) = rb.irreducible_buses
"""
    get_bus_reduction_map(rb::NetworkReductionData)

Get the bus reduction map from NetworkReductionData.

# Arguments
- `rb::NetworkReductionData`: The network reduction data

# Returns
- `Dict{Int, Set{Int}}`: Dictionary mapping retained buses to sets of removed buses
"""
get_bus_reduction_map(rb::NetworkReductionData) = rb.bus_reduction_map
get_reverse_bus_search_map(rb::NetworkReductionData) = rb.reverse_bus_search_map
get_direct_branch_map(rb::NetworkReductionData) = rb.direct_branch_map
get_reverse_direct_branch_map(rb::NetworkReductionData) = rb.reverse_direct_branch_map
get_parallel_branch_map(rb::NetworkReductionData) = rb.parallel_branch_map
get_reverse_parallel_branch_map(rb::NetworkReductionData) = rb.reverse_parallel_branch_map
get_series_branch_map(rb::NetworkReductionData) = rb.series_branch_map
get_reverse_series_branch_map(rb::NetworkReductionData) = rb.reverse_series_branch_map
get_removed_buses(rb::NetworkReductionData) = rb.removed_buses
get_removed_arcs(rb::NetworkReductionData) = rb.removed_arcs
get_removed_arc_to_surviving_bus(rb::NetworkReductionData) = rb.removed_arc_to_surviving_bus
get_added_admittance_map(rb::NetworkReductionData) = rb.added_admittance_map
get_added_arc_impedance_map(rb::NetworkReductionData) = rb.added_arc_impedance_map

"""
    get_retained_zero_impedance_arcs(nr::NetworkReductionData) -> Set{Tuple{Int, Int}}

The arcs of the reduced network that stand for a retained zero-impedance connection: the arc
holds at least one non-transformer branch that meets the criterion of
[`ZeroImpedanceBranchReduction`](@ref), and the reduction did not merge the ends of the arc.
This occurs when a caller protects both end buses (`irreducible_components`, a closed
switch, a `VirtualMODF` outage), or when a transformer is in parallel with the branch.

- Each element is on the arc axis of the reduced matrix, with the same orientation.
- The set is complete and final after the build and after each later reduction.
- The set is empty when the reduction merged every zero-impedance branch.
- A matrix that `from_hdf5` restored has the same set as the matrix that was written.
- A later `NetworkModification` does not change the set.

The arc keeps the large admittance of the branch. A branch with `r == x == 0` uses the
`minimum_retained_impedance` of the reduction. The returned `Set` is the data of `nr`, not a
copy: do not mutate it.
"""
get_retained_zero_impedance_arcs(nr::NetworkReductionData) = nr.retained_zero_impedance_arcs

# Moves each retained arc to its key in the branch maps after a reduction, and drops the arcs
# that no longer exist.
function _remap_retained_zero_impedance_arcs!(
    nr::NetworkReductionData,
    merged_bus_pairs::Dict{Int, Int},
)
    isempty(nr.retained_zero_impedance_arcs) && return
    arc_ax = Set(get_arc_axis(nr))
    remapped = Set{Tuple{Int, Int}}()
    for (from, to) in nr.retained_zero_impedance_arcs
        arc = (get(merged_bus_pairs, from, from), get(merged_bus_pairs, to, to))
        if arc in arc_ax
            push!(remapped, arc)
        elseif reverse(arc) in arc_ax
            push!(remapped, reverse(arc))
        end
    end
    nr.retained_zero_impedance_arcs = remapped
    return
end

"""
    get_reductions(rb::NetworkReductionData)

Get the reduction container from NetworkReductionData.

# Arguments
- `rb::NetworkReductionData`: The network reduction data

# Returns
- `ReductionContainer`: Container with the applied network reductions
"""
get_reductions(rb::NetworkReductionData) = rb.reductions

"""
    get_applied_reductions(rb::NetworkReductionData)

The reductions `rb` was built with, in the order `Ybus` must re-apply them to reproduce it:
zero-impedance first, then radial, degree-two and Ward (Ward must be last). Rebuild with
`Ybus(sys; network_reductions = get_applied_reductions(rb))`.
"""
function get_applied_reductions(rb::NetworkReductionData)
    c = get_reductions(rb)
    applied = NetworkReduction[]
    has_zero_impedance_reduction(c) && push!(applied, c.zero_impedance_reduction)
    has_radial_reduction(c) && push!(applied, c.radial_reduction)
    has_degree_two_reduction(c) && push!(applied, c.degree_two_reduction)
    has_ward_reduction(c) && push!(applied, c.ward_reduction)
    return applied
end

has_radial_reduction(rb::NetworkReductionData) = has_radial_reduction(rb.reductions)
has_degree_two_reduction(rb::NetworkReductionData) = has_degree_two_reduction(rb.reductions)
has_ward_reduction(rb::NetworkReductionData) = has_ward_reduction(rb.reductions)

function Base.isempty(rb::NetworkReductionData)
    for field in fieldnames(NetworkReductionData)
        if !isempty(getfield(rb, field))
            return false
        end
    end
    return true
end

function Base.empty!(rb::NetworkReductionData)
    for field in fieldnames(NetworkReductionData)
        empty!(getfield(rb, field))
    end
    return
end

"""
   get_ac_transmission_types(network_reduction_data::NetworkReductionData)

Gets the concrete types of all AC transmission branches included in an instance of NetworkReductionData

# Arguments
- `network_reduction_data::NetworkReductionData`

# Returns
- `Set{DataType}`: Vector of the retained branch types.
"""
function get_ac_transmission_types(network_reduction_data::NetworkReductionData)
    direct_types = Set{DataType}(
        _get_segment_type.(keys(network_reduction_data.reverse_direct_branch_map)),
    )
    parallel_types =
        Set{DataType}(typeof.(keys(network_reduction_data.reverse_parallel_branch_map)))
    series_types =
        Set{DataType}(typeof.(keys(network_reduction_data.reverse_series_branch_map)))
    return union(direct_types, parallel_types, series_types)
end

##############################################################################
########################### Auxiliary functions ##############################
##############################################################################

isequal(rb1::NetworkReductionData, rb2::NetworkReductionData) =
    _fieldwise_equal(rb1, rb2)

"""
Interface to obtain the parent bus number of a reduced bus when radial branches are eliminated

# Arguments
- `rb::NetworkReduction`: NetworkReduction object
- `bus_number::Int`: Bus number of the reduced bus
"""
function get_mapped_bus_number(rb::NetworkReductionData, bus_number::Int)
    return get(rb.reverse_bus_search_map, bus_number, bus_number)
end

"""
Interface to obtain the parent bus number of a reduced bus when radial branches are eliminated

# Arguments
- `rb::NetworkReduction`: NetworkReduction object
- `bus::ACBus`: Reduced bus
"""
function get_mapped_bus_number(rb::NetworkReductionData, bus::PSY.ACBus)
    return get_mapped_bus_number(rb, PSY.get_number(bus))
end

"""
Interface to obtain the arc axis based on the network reduction data
"""
function get_arc_axis(nr::NetworkReductionData)
    maps = (
        nr.direct_branch_map,
        nr.parallel_branch_map,
        nr.series_branch_map,
        nr.added_arc_impedance_map,
    )
    arc_ax = Vector{Tuple{Int, Int}}()
    sizehint!(arc_ax, sum(length, maps))
    for m in maps
        append!(arc_ax, keys(m))
    end
    return unique!(arc_ax)
end

function Base.show(io::IO, ::MIME{Symbol("text/plain")}, nrd::NetworkReductionData)
    println("Network Reduction Summary:")
    println("\tNumber of remapped buses: $(length(nrd.reverse_bus_search_map))")
    println("\tNumber of direct branch mappings: $(length(nrd.direct_branch_map))")
    println(
        "\tNumber of parallel arcs (number of branches): $(length(nrd.parallel_branch_map)) ($(length(nrd.reverse_parallel_branch_map)))",
    )
    println(
        "\tNumber of series arcs (number of branches): $(length(nrd.series_branch_map)) ($(length(nrd.reverse_series_branch_map)))",
    )
    println("\tNumber of removed buses: $(length(nrd.removed_buses))")
    println("\tNumber of removed arcs: $(length(nrd.removed_arcs))")
    println("\tNumber of added arcs: $(length(nrd.added_arc_impedance_map))")
    println("\tNumber of added admittances: $(length(nrd.added_admittance_map))")
end
