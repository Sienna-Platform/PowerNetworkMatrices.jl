"""
Holds the Ybus build configuration and the applied reduction specs.

- `exempt_buses`: the buses the radial and degree-two reductions keep: those selected by
  `Ybus(sys; irreducible_buses)`, the buses of each closed switch, and the buses internal
  callers pass to the build
- `closed_switches`: names of the available switches passed as `Ybus(sys; closed_switches)`,
  included in the network as closed regardless of their `branch_status`
- `user_kept_arcs`: the `(from, to)` bus numbers of every selected AC branch, transformer
  winding and closed switch; the zero-impedance merge never joins the two ends of one
- `user_kept_branches`: the ids of the selected branches and closed switches
- `user_kept_hvdc_terminals`: the `(from, to)` bus numbers of every selected two-terminal
  HVDC line; the zero-impedance merge never joins its two terminals

The zero-impedance merge reads only the kept arcs and the kept HVDC terminals: it can merge
an exempt bus into another bus, so a selected branch or a closed switch keeps its arc while
its buses merge like any other. The radial and degree-two reductions read only
`exempt_buses` (see `get_reduction_exempt_buses`), each resolved to the bus it merged into,
so they keep the merged ends of every selected branch and closed switch; per-step
`NetworkReductionData.irreducible_buses` adds each reduction's system-derived complement on
top. A Ward reduction keeps only its study buses, so it rejects a study area that leaves out
any exempt bus, resolved the same way.

When the merge skips a zero-impedance arc to keep a kept arc, it warns once per closed
switch if a zero-impedance closed switch is on the skipped arc or on the kept arc (see
[`Ybus`](@ref)). Otherwise it logs at debug level if a selected branch on the skipped arc is
itself zero-impedance, and at info level naming both arcs if not. A skip that keeps the
terminals of a selected HVDC line apart logs at info level naming the line. A merge that
would join the terminals of an available HVDC line that is not selected throws an
`IS.DataFormatError`.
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

The buses the radial and degree-two reductions keep: those selected by
`Ybus(sys; irreducible_buses)`, the buses of every switch in [`get_closed_switches`](@ref),
and the buses internal callers pass to the build (VirtualMODF outage protection). The
zero-impedance merge can merge them; the reductions then keep the bus each merged into.
"""
get_reduction_exempt_buses(rb::ReductionContainer) = rb.exempt_buses

"""
$(TYPEDSIGNATURES)

Return the `(from, to)` bus-number pairs of the selected AC branches, transformer windings
and closed switches (see [`get_closed_switches`](@ref)). The zero-impedance merge never
joins the two ends of a kept arc into one bus.
"""
get_user_kept_arcs(rb::ReductionContainer) = rb.user_kept_arcs

"""
$(TYPEDSIGNATURES)

Return the ids of the selected branches and closed switches whose arcs the zero-impedance
merge keeps.
"""
get_user_kept_branches(rb::ReductionContainer) = rb.user_kept_branches

"""
$(TYPEDSIGNATURES)

Return the `(from, to)` bus-number pairs of the two-terminal HVDC lines selected through
`Ybus(sys; irreducible_buses)`. The zero-impedance merge never joins the two terminals of a
selected HVDC line into one bus; the zero-impedance branch that would join them keeps its
arc.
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

# `exempt_buses`, `closed_switches`, `user_kept_arcs`, `user_kept_branches`,
# `user_kept_hvdc_terminals` and `zero_impedance_reduction` are configuration, seeded once
# at Ybus construction; per-reduction steps never update them.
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

# Configuration fields (exempt_buses, closed_switches, user_kept_arcs, user_kept_branches,
# user_kept_hvdc_terminals, zero_impedance_reduction) don't count toward emptiness; only
# applied-reduction slots do.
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
