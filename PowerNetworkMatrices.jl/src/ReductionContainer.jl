"""
Holds the Ybus build configuration and the applied reduction specs.

- `user_irreducible_buses`: the buses the user passed as `Ybus(sys; irreducible_buses)`
- `irreducible_branch_buses`: the buses of the available branches passed as
  `Ybus(sys; irreducible_branches)` and of the closed switches, kept out of every reduction
  because the reductions keep those branches as arcs
- `closed_switches`: names of the available switches passed as `Ybus(sys; closed_switches)`,
  included in the network as closed regardless of their `branch_status`

The zero-impedance, radial and degree-two reductions exempt the union of the user and
irreducible-branch sets (see `get_reduction_exempt_buses`); per-step
`NetworkReductionData.irreducible_buses` adds each reduction's system-derived complement on
top. A Ward reduction keeps only its study buses, so it rejects a study area that leaves out
an irreducible-branch bus.
"""
@kwdef mutable struct ReductionContainer
    user_irreducible_buses::Set{Int} = Set{Int}()
    irreducible_branch_buses::Set{Int} = Set{Int}()
    closed_switches::Set{String} = Set{String}()
    zero_impedance_reduction::Union{Nothing, ZeroImpedanceBranchReduction} = nothing
    radial_reduction::Union{Nothing, RadialReduction} = nothing
    degree_two_reduction::Union{Nothing, DegreeTwoReduction} = nothing
    ward_reduction::Union{Nothing, WardReduction} = nothing
end

get_user_irreducible_buses(rb::ReductionContainer) = rb.user_irreducible_buses

"""
    get_irreducible_branch_buses(rb::ReductionContainer) -> Set{Int}

The buses the Ybus build keeps for irreducible branches: those of every available branch passed
as `Ybus(sys; irreducible_branches)` and of every switch in [`get_closed_switches`](@ref).
"""
get_irreducible_branch_buses(rb::ReductionContainer) = rb.irreducible_branch_buses

"""
    get_closed_switches(rb::ReductionContainer) -> Set{String}

Names of the available switches passed as `Ybus(sys; closed_switches)`, which the build
included as closed regardless of their `branch_status`.
"""
get_closed_switches(rb::ReductionContainer) = rb.closed_switches

"""
    get_reduction_exempt_buses(rb::ReductionContainer) -> Set{Int}

The buses the zero-impedance, radial and degree-two reductions keep: the user's irreducible
buses and the irreducible-branch buses.
"""
get_reduction_exempt_buses(rb::ReductionContainer) =
    union(rb.user_irreducible_buses, rb.irreducible_branch_buses)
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

# `user_irreducible_buses`, `irreducible_branch_buses`, `closed_switches` and
# `zero_impedance_reduction` are configuration, seeded once at Ybus construction;
# per-reduction steps never update them.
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

# Configuration fields (user_irreducible_buses, irreducible_branch_buses, closed_switches,
# zero_impedance_reduction) don't count toward emptiness; only applied-reduction slots do.
function Base.isempty(rb::ReductionContainer)
    return all(isnothing, (rb.radial_reduction, rb.degree_two_reduction, rb.ward_reduction))
end

function Base.empty!(rb::ReductionContainer)
    empty!(rb.user_irreducible_buses)
    empty!(rb.irreducible_branch_buses)
    empty!(rb.closed_switches)
    rb.zero_impedance_reduction = nothing
    rb.radial_reduction = nothing
    rb.degree_two_reduction = nothing
    rb.ward_reduction = nothing
    return rb
end
