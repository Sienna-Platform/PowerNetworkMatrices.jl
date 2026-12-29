# ZIBR `get_reduction` and helpers. Separated from the spec file so the
# struct can precede `ReductionContainer` in the include order while this
# dispatch (which needs `Ybus`) follows it.

_is_transformer(::PSY.TwoWindingTransformer) = true
# Three-winding transformer windings are one-to-one arcs in `direct_branch_map`; they are
# transformer arcs and must be excluded from zero-impedance bus merging like any transformer.
_is_transformer(::ThreeWindingTransformerCircuit) = true
_is_transformer(::PSY.ACTransmission) = false
# Without this, aggregates hit the blanket `false`; recursive for nesting.
_is_transformer(seg::AbstractReductionAggregate) = any(_is_transformer, seg)

# Series admittance `Y_l = 1 / (r + x im)` from a branch's `(r, x)`, with the
# `r == x == 0` -> `min_x_eps` substitution applied during Ybus assembly so the
# branch is judged against the admittance it contributed. Computed directly from
# `(r, x)` rather than via `ybus_branch_entries`, which would rebuild the full 2x2.
function _series_admittance(r::Float64, x::Float64, min_x_eps::Float64)
    return inv(complex(r, _retained_x(r, x, min_x_eps)))
end

# True for a branch with near-zero resistance (`abs(r) <= resistance_tolerance`, default `0.0` ⇒
# exact `r == 0`) whose series admittance reaches the threshold (`|y| >= susceptance_threshold`).
# Reads `(r, x)` once and bails on a too-large resistance before touching `x`.
function _is_zero_impedance_branch(
    br::PSY.ACTransmission,
    susceptance_threshold::Float64,
    min_x_eps::Float64,
    resistance_tolerance::Float64,
)
    r = _branch_r(br, u"SU")
    abs(r) <= resistance_tolerance || return false
    x = _branch_x(br, u"SU")
    return abs(_series_admittance(r, x, min_x_eps)) >= susceptance_threshold
end

# An aggregate has no `(r, x)` of its own, and merging the endpoints of a composite arc would
# discard its interior. ZIBR runs before every other reduction, so nothing routes one here.
_is_zero_impedance_branch(
    seg::AbstractReductionAggregate,
    ::Float64,
    ::Float64,
    ::Float64,
) = error(
    "Zero-impedance eligibility is a per-branch property, but $(get_name(seg)) is a " *
    "reduction aggregate; judge its members individually.",
)

# An arc is zero-impedance iff some individual non-transformer branch on it qualifies; the
# parallel combination is never considered. So an `r ≈ 0` jumper in parallel with a normal
# line merges the buses (the jumper qualifies on its own), while branches that only
# collectively exceed the threshold do not merge.
function _is_zero_impedance_arc(
    br::PSY.ACTransmission,
    susceptance_threshold::Float64,
    min_x_eps::Float64,
    resistance_tolerance::Float64,
)
    _is_transformer(br) && return false
    return _is_zero_impedance_branch(
        br, susceptance_threshold, min_x_eps, resistance_tolerance)
end

function _is_zero_impedance_arc(
    parallel_br::AbstractBranchesParallel,
    susceptance_threshold::Float64,
    min_x_eps::Float64,
    resistance_tolerance::Float64,
)
    # Transformer-bearing arcs are excluded from zero-impedance bus merging.
    _is_transformer(parallel_br) && return false
    return _has_zero_impedance_member(
        parallel_br, susceptance_threshold, min_x_eps, resistance_tolerance)
end

# Also true for a zero-impedance jumper beside a transformer, which keeps the arc.
_has_zero_impedance_member(br::PSY.ACTransmission, args::Vararg{Float64, 3}) =
    _is_zero_impedance_arc(br, args...)
_has_zero_impedance_member(bp::AbstractBranchesParallel, args::Vararg{Float64, 3}) =
    any(br -> _is_zero_impedance_arc(br, args...), bp)

# For an arc with a zero-impedance member only.
_mixes_impedances(::PSY.ACTransmission, ::Vararg{Float64, 3}) = false
_mixes_impedances(bp::AbstractBranchesParallel, args::Vararg{Float64, 3}) =
    any(br -> !_is_zero_impedance_arc(br, args...), bp)

# The power flow types a merged bus from its survivor alone, so a merge keeps the end
# that controls the most: REF over PV over PQ.
_bus_type_rank(bustype::Union{Nothing, ACBusTypes.Value}) =
    if bustype == ACBusTypes.REF || bustype == ACBusTypes.SLACK
        3
    elseif bustype == ACBusTypes.PV
        2
    else
        1
    end

_is_closed_switch(switch::PSY.DiscreteControlledACBranch, closed_switches::Set{String}) =
    PSY.get_name(switch) in closed_switches
_is_closed_switch(::PSY.ACTransmission, ::Set{String}) = false
_is_closed_switch(parallel_br::AbstractBranchesParallel, closed_switches::Set{String}) =
    any(br -> _is_closed_switch(br, closed_switches), parallel_br)

# A closed switch keeps its buses so that it stays an arc, so skipping its merge is expected;
# it warns that the ComplexF32 Ybus diagonal at its buses is approximate. Any other skip means
# irreducible buses blocked a merge. Each switch, and each bus pair, warns once per process.
function _log_skipped_zero_impedance_merge(
    br::PSY.ACTransmission,
    from_no::Int,
    to_no::Int,
    closed_switches::Set{String},
    min_x_eps::Float64,
)
    if _is_closed_switch(br, closed_switches)
        _foreach_closed_switch(br, closed_switches) do switch
            _warn_zero_impedance_closed_switch(switch, from_no, to_no, min_x_eps)
        end
    else
        @warn "Zero-impedance branch between two irreducible buses $from_no and $to_no; skipping merge." maxlog =
            1 _id = (:zero_impedance_irreducible_pair, from_no, to_no)
    end
    return
end

# Calls `f` on each switch of `br` listed in `closed_switches`: `br` itself, or the members of a
# parallel group.
_foreach_closed_switch(f::F, ::PSY.ACTransmission, ::Set{String}) where {F <: Function} =
    nothing
function _foreach_closed_switch(
    f::F,
    switch::PSY.DiscreteControlledACBranch,
    closed_switches::Set{String},
) where {F <: Function}
    _is_closed_switch(switch, closed_switches) && f(switch)
    return
end
function _foreach_closed_switch(
    f::F,
    parallel_br::AbstractBranchesParallel,
    closed_switches::Set{String},
) where {F <: Function}
    for br in parallel_br
        _foreach_closed_switch(f, br, closed_switches)
    end
    return
end

# A zero-impedance switch adds a series admittance of at least the reduction's susceptance
# threshold (`1/min_x_eps` when `r == x == 0`) to its buses' diagonals, which the ComplexF32
# Ybus stores to half a Float32 step at their magnitude. The DC matrices are Float64.
function _warn_zero_impedance_closed_switch(
    switch::PSY.DiscreteControlledACBranch,
    from_no::Int,
    to_no::Int,
    min_x_eps::Float64,
)
    name = get_name(switch)
    step = eps(Float32(abs(_finite_series_susceptance(switch, min_x_eps)))) / 2
    @warn "Zero-impedance closed switch $name between buses $from_no and $to_no is kept as an arc. It is exact in the DC matrices, but the $(YBUS_ELTYPE) Ybus diagonal at its buses is accurate only to half a Float32 step at the diagonal's magnitude, eps(Float32(abs(Y[i, i])))/2: about $step pu from this switch alone." maxlog =
        1 _id = (:zero_impedance_closed_switch, name)
    return
end

# Positions in `bus_lookup` of the buses of the zero-impedance closed switches, alone or in a
# parallel group, that `_zero_impedance_merges` keeps as arcs. A closed switch's buses are
# exempt from the reductions, so every such switch stays an arc.
function _zero_impedance_switch_bus_indices(
    nrd::NetworkReductionData,
    reduction::ZeroImpedanceBranchReduction,
    bus_lookup::Dict{Int, Int},
)
    indices = Int[]
    closed_switches = get_closed_switches(get_reductions(nrd))
    isempty(closed_switches) && return indices
    susceptance_threshold = get_susceptance_threshold(reduction)
    min_x_eps = get_minimum_retained_impedance(reduction)
    resistance_tolerance = get_resistance_tolerance(reduction)
    for branch_map in (get_direct_branch_map(nrd), get_parallel_branch_map(nrd))
        for (arc_key, br) in branch_map
            _is_closed_switch(br, closed_switches) || continue
            _is_zero_impedance_arc(
                br, susceptance_threshold, min_x_eps, resistance_tolerance) || continue
            push!(indices, bus_lookup[arc_key[1]], bus_lookup[arc_key[2]])
        end
    end
    return unique!(sort!(indices))
end

function get_reduction(
    ybus::Ybus,
    sys::PSY.System,
    reduction::ZeroImpedanceBranchReduction,
)
    return _zero_impedance_merges(get_network_reduction_data(ybus), sys, reduction)
end

# Reads no Ybus values, so assembly can call it before stamping. It does not write `nrd`: the
# result holds each arc with a zero-impedance branch that it does not merge.
function _zero_impedance_merges(
    nrd::NetworkReductionData,
    sys::PSY.System,
    reduction::ZeroImpedanceBranchReduction,
)
    nr = NetworkReductionData()
    exempt = get_reduction_exempt_buses(get_reductions(nrd))
    closed_switches = get_closed_switches(get_reductions(nrd))
    hvdc_terminals = [
        (PSY.get_number(PSY.get_from(arc)), PSY.get_number(PSY.get_to(arc))) for
        arc in PSY.get_arc.(PSY.get_components(PSY.TwoTerminalHVDC, sys))
    ]
    bus_type_rank = Dict{Int, Int}(
        PSY.get_number(b) => _bus_type_rank(PSY.get_bustype(b)) for
        b in PSY.get_components(PSY.ACBus, sys)
    )
    susceptance_threshold = get_susceptance_threshold(reduction)
    # Match the substitute reactance used for `r == x == 0` branches during assembly,
    # so a branch's merge eligibility is judged against the admittance it contributed.
    min_x_eps = get_minimum_retained_impedance(reduction)
    resistance_tolerance = get_resistance_tolerance(reduction)
    mixed_groups = 0
    # ZIBR is the first reduction applied, so only the direct and parallel branch maps
    # are populated; series/3W arcs do not exist yet (3W arcs are transformers anyway).
    # Iterating the maps gives the merge granularity directly (one entry per arc) and
    # lets us examine each branch, matching PSS(e), instead of the summed Ybus entry.
    for branch_map in (get_direct_branch_map(nrd), get_parallel_branch_map(nrd))
        for (arc_key, br) in branch_map
            _has_zero_impedance_member(
                br, susceptance_threshold, min_x_eps, resistance_tolerance) || continue
            mixed_groups += _mixes_impedances(
                br, susceptance_threshold, min_x_eps, resistance_tolerance)
            # A zero-impedance jumper beside a transformer keeps the arc.
            if _is_transformer(br)
                push!(nr.retained_zero_impedance_arcs, arc_key)
                continue
            end
            from_no = get(nr.reverse_bus_search_map, arc_key[1], arc_key[1])
            to_no = get(nr.reverse_bus_search_map, arc_key[2], arc_key[2])
            from_irred = from_no ∈ exempt
            to_irred = to_no ∈ exempt
            if from_no == to_no
                # Both endpoints already resolve into the same merged group: the arc is a
                # self-loop, not a skipped merge, so it still has to be dropped.
                push!(nr.removed_arcs, arc_key)
                continue
            elseif from_irred && to_irred
                _log_skipped_zero_impedance_merge(
                    br,
                    from_no,
                    to_no,
                    closed_switches,
                    min_x_eps,
                )
                push!(nr.retained_zero_impedance_arcs, arc_key)
                continue
            elseif _joins_hvdc_terminals(nr, hvdc_terminals, from_no, to_no)
                throw(
                    IS.DataFormatError(
                        "Zero-impedance branch $arc_key is parallel to a two-terminal HVDC line between buses $from_no and $to_no. Fix the system data.",
                    ),
                )
            elseif to_irred ||
                   (!from_irred && bus_type_rank[to_no] > bus_type_rank[from_no])
                # Flip so the irreducible bus, else the stronger bus type, survives. Both
                # ends are merged-group roots, so a chain of merges ends on its strongest bus.
                from_no, to_no = to_no, from_no
            end

            _update_bus_maps!(
                nr.reverse_bus_search_map,
                nr.bus_reduction_map,
                to_no,
                from_no,
            )
            push!(nr.removed_arcs, arc_key)
        end
    end
    nr.merged_bus_pairs = copy(nr.reverse_bus_search_map)
    iszero(mixed_groups) ||
        @warn "$mixed_groups group(s) of parallel branches mix zero-impedance and finite-impedance branches. The zero-impedance branch shorts its group."
    return nr
end

# Moves the retained arcs of `nr_new` to `nr`. A reduction that merges nothing is then empty,
# and is not applied.
function _take_retained_arcs!(nr::NetworkReductionData, nr_new::NetworkReductionData)
    union!(nr.retained_zero_impedance_arcs, nr_new.retained_zero_impedance_arcs)
    empty!(nr_new.retained_zero_impedance_arcs)
    return
end

# A zero-impedance path between both terminals of a two-terminal HVDC line is invalid
# data: the merge makes the HVDC line a self-loop.
function _joins_hvdc_terminals(
    nr::NetworkReductionData,
    hvdc_terminals::Vector{Tuple{Int, Int}},
    a::Int,
    b::Int,
)
    for (from_no, to_no) in hvdc_terminals
        from_root = get(nr.reverse_bus_search_map, from_no, from_no)
        to_root = get(nr.reverse_bus_search_map, to_no, to_no)
        if (from_root == a && to_root == b) || (from_root == b && to_root == a)
            return true
        end
    end
    return false
end

# Merged endpoints get only the shunt part, summed in Float64: a large series admittance
# stamped in Float32 would round the merged diagonal. 3W windings are never merged.
function _stamp_merged_branches_as_shunts!(
    y11::Vector{YBUS_ELTYPE},
    y12::Vector{YBUS_ELTYPE},
    y21::Vector{YBUS_ELTYPE},
    y22::Vector{YBUS_ELTYPE},
    branches::YbusACBranches,
    fb::Vector{Int},
    tb::Vector{Int},
    bus_ax::Vector{Int},
    nr::NetworkReductionData,
    merges::NetworkReductionData,
)
    _foreach_ybus_branch(branches) do br, ix
        from_root = get_mapped_bus_number(merges, bus_ax[fb[ix]])
        if from_root == get_mapped_bus_number(merges, bus_ax[tb[ix]])
            Y11, Y12, Y21, Y22 = ybus_branch_entries(br, nr)
            y11[ix] = Y11 + Y12
            y12[ix] = zero(YBUS_ELTYPE)
            y21[ix] = zero(YBUS_ELTYPE)
            y22[ix] = Y22 + Y21
        end
    end
    return
end
