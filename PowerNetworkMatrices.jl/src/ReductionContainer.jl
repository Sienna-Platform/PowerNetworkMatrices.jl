"""
Holds the Ybus build configuration and the applied reduction specs.

- `exempt_buses`: the buses the radial and degree-two reductions keep, each resolved to the
  bus the zero-impedance merge put it in (see [`get_reduction_exempt_buses`](@ref)). A Ward
  reduction rejects a study area that leaves out any of them.
- `closed_switches`: names of the available switches passed as `Ybus(sys; closed_switches)`,
  included in the network as closed regardless of their `branch_status`
- `user_kept_arcs`: the arcs of the kept branches and closed switches, and the terminal pairs
  of the two-terminal HVDC lines included in `irreducible_components` (see
  [`get_user_kept_arcs`](@ref))
- `user_kept_branches`: the ids of the kept branches and closed switches
- `user_kept_hvdc_terminals`: the terminal pairs of the two-terminal HVDC lines included in
  `irreducible_components`, which `user_kept_arcs` also holds (see
  [`get_user_kept_hvdc_terminals`](@ref))

The zero-impedance merge reads only the kept arcs, never the exempt buses; [`Ybus`](@ref)
describes how it logs a skipped merge.
"""
@kwdef mutable struct ReductionContainer
    exempt_buses::Set{Int} = Set{Int}()
    closed_switches::Set{String} = Set{String}()
    user_kept_arcs::Set{Tuple{Int, Int}} = Set{Tuple{Int, Int}}()
    user_kept_branches::Set{Int} = Set{Int}()
    user_kept_hvdc_terminals::Set{Tuple{Int, Int}} = Set{Tuple{Int, Int}}()
    zero_impedance_reduction::Union{Nothing, ZeroImpedanceBranchReduction} = nothing
    radial_reduction::Union{Nothing, RadialReduction} = nothing
    degree_two_reduction::Union{Nothing, DegreeTwoReduction} = nothing
    ward_reduction::Union{Nothing, WardReduction} = nothing
end

"""
    get_closed_switches(rb::ReductionContainer) -> Set{String}

Names of the available switches passed as `Ybus(sys; closed_switches)`, which the build
included as closed regardless of their `branch_status`.
"""
get_closed_switches(rb::ReductionContainer) = rb.closed_switches

"""
    get_reduction_exempt_buses(rb::ReductionContainer) -> Set{Int}

The buses the radial and degree-two reductions keep: those that
`Ybus(sys; irreducible_components)` includes and the buses of every switch in
[`get_closed_switches`](@ref). `VirtualMODF(sys)` adds, after the zero-impedance merge, the
buses of the outaged and monitored components in the network. The zero-impedance merge can
merge them; the reductions then keep the bus each merged into.
"""
get_reduction_exempt_buses(rb::ReductionContainer) = rb.exempt_buses

"""
$(TYPEDSIGNATURES)

Return the `(from, to)` bus-number pairs of the kept AC branches, transformer windings and
closed switches (see [`get_closed_switches`](@ref)), and the terminal pairs of the
two-terminal HVDC lines included in `Ybus(sys; irreducible_components)`. The kept branches
are those included in `irreducible_components` and, for `VirtualMODF(sys)`, the outaged and
monitored AC branches; each counts only when the build stamps it (available, and for a
switch closed by its status or through `closed_switches`). The zero-impedance merge never
joins the two buses of a kept pair into one bus.
"""
get_user_kept_arcs(rb::ReductionContainer) = rb.user_kept_arcs

"""
$(TYPEDSIGNATURES)

Return the `IS.get_id` values of the kept AC branches and closed switches, whose arcs the
zero-impedance merge never collapses into one bus. The kept branches are those included in
`Ybus(sys; irreducible_components)`, the switches passed as `Ybus(sys; closed_switches)`
and, for `VirtualMODF(sys)`, the outaged and monitored AC branches; each counts only when the
build stamps it. The internal `get_user_kept_arcs` returns their arcs.
"""
get_user_kept_branches(rb::ReductionContainer) = rb.user_kept_branches

"""
$(TYPEDSIGNATURES)

Return the `(from, to)` bus-number pairs of the two-terminal HVDC lines included in
`Ybus(sys; irreducible_components)`. The zero-impedance merge never joins the two terminals of
such a line into one bus. The internal `get_user_kept_arcs` holds these pairs too.
"""
get_user_kept_hvdc_terminals(rb::ReductionContainer) = rb.user_kept_hvdc_terminals

get_zero_impedance_reduction(rb::ReductionContainer) = rb.zero_impedance_reduction
has_zero_impedance_reduction(rb::ReductionContainer) =
    !isnothing(rb.zero_impedance_reduction)
has_radial_reduction(rb::ReductionContainer) = !isnothing(rb.radial_reduction)
has_degree_two_reduction(rb::ReductionContainer) = !isnothing(rb.degree_two_reduction)
has_ward_reduction(rb::ReductionContainer) = !isnothing(rb.ward_reduction)

function _reject_after_ward(prior_reductions::ReductionContainer)
    has_ward_reduction(prior_reductions) &&
        throw(IS.DataFormatError("Ward reduction must be the last applied reduction"))
    return
end

# Dispatched on the new reduction's concrete type: reject duplicates and reductions after Ward.
function validate_reduction_type(
    ::ZeroImpedanceBranchReduction,
    prior_reductions::ReductionContainer,
)
    _reject_after_ward(prior_reductions)
    return
end

function validate_reduction_type(
    ::RadialReduction,
    prior_reductions::ReductionContainer,
)
    _reject_after_ward(prior_reductions)
    has_radial_reduction(prior_reductions) &&
        throw(IS.DataFormatError("Radial reduction is applied twice to the same system"))
    has_degree_two_reduction(prior_reductions) &&
        @warn "When applying both RadialReduction and DegreeTwoReduction, it is likely beneficial to apply RadialReduction first."
    return
end

function validate_reduction_type(
    ::DegreeTwoReduction,
    prior_reductions::ReductionContainer,
)
    _reject_after_ward(prior_reductions)
    has_degree_two_reduction(prior_reductions) &&
        throw(
            IS.DataFormatError("Degree two reduction is applied twice to the same system"),
        )
    return
end

function validate_reduction_type(
    ::WardReduction,
    prior_reductions::ReductionContainer,
)
    has_ward_reduction(prior_reductions) &&
        throw(IS.DataFormatError("Ward reduction is applied twice to the same system"))
    return
end

# The configuration fields are seeded at Ybus construction (VirtualMODF extends
# `exempt_buses` after the zero-impedance merge); per-reduction steps never update them.
function add_reduction!(r1::ReductionContainer, r2::ReductionContainer)
    if has_radial_reduction(r2)
        r1.radial_reduction = r2.radial_reduction
    end
    if has_degree_two_reduction(r2)
        r1.degree_two_reduction = r2.degree_two_reduction
    end
    if has_ward_reduction(r2)
        r1.ward_reduction = r2.ward_reduction
    end
end

Base.:(==)(x::ReductionContainer, y::ReductionContainer) = _fieldwise_equal(x, y)

# Configuration fields don't count toward emptiness; only applied-reduction slots do.
function Base.isempty(rb::ReductionContainer)
    return all(isnothing, (rb.radial_reduction, rb.degree_two_reduction, rb.ward_reduction))
end

function Base.empty!(rb::ReductionContainer)
    empty!(rb.exempt_buses)
    empty!(rb.closed_switches)
    empty!(rb.user_kept_arcs)
    empty!(rb.user_kept_branches)
    empty!(rb.user_kept_hvdc_terminals)
    rb.zero_impedance_reduction = nothing
    rb.radial_reduction = nothing
    rb.degree_two_reduction = nothing
    rb.ward_reduction = nothing
    return rb
end
