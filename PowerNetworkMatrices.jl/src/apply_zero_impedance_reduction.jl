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
    return any(
        _is_zero_impedance_branch(
            br,
            susceptance_threshold,
            min_x_eps,
            resistance_tolerance,
        )
        for br in parallel_br
    )
end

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

function get_reduction(
    ybus::Ybus,
    sys::PSY.System,
    reduction::ZeroImpedanceBranchReduction,
)
    merges, _ = _zero_impedance_merges(get_network_reduction_data(ybus), sys, reduction)
    return merges
end

# Returns the merges and the zero-impedance arcs the merge skipped, which stay arcs. Reads no
# Ybus values, so assembly can call it before stamping.
function _zero_impedance_merges(
    nrd::NetworkReductionData,
    sys::PSY.System,
    reduction::ZeroImpedanceBranchReduction,
)
    nr = NetworkReductionData()
    bus_type_rank = Dict{Int, Int}(
        PSY.get_number(b) => _bus_type_rank(PSY.get_bustype(b)) for
        b in PSY.get_components(PSY.ACBus, sys)
    )
    zero_impedance_arcs = _zero_impedance_arc_keys(nrd, reduction)
    reductions = get_reductions(nrd)
    skipped = Tuple{Int, Int}[]
    guard = _MergeGuard(
        zero_impedance_arcs,
        get_user_kept_arcs(reductions),
        sys,
        get_user_kept_hvdc_terminals(reductions),
    )
    for arc_key in zero_impedance_arcs
        from_no, to_no = _remap_pair(nr, arc_key)
        if from_no == to_no
            # Both endpoints already resolve into the same merged group: the arc is a
            # self-loop, not a skipped merge, so it still has to be dropped.
            push!(nr.removed_arcs, arc_key)
            continue
        end
        ix = _blocking_pair_index(guard, nr, from_no, to_no)
        if ix > 0
            if _is_kept_arc_pair(guard, ix)
                @debug "Zero-impedance arc $arc_key is not merged: merging it would join the ends of kept arc $(guard.pairs[ix])."
                push!(skipped, arc_key)
            elseif _is_kept_hvdc_pair(guard, ix)
                _log_hvdc_skip(arc_key, guard.pairs[ix], _hvdc_line_name(guard, ix))
                push!(skipped, arc_key)
            else
                name = _hvdc_line_name(guard, ix)
                terminal_a, terminal_b = guard.pairs[ix]
                throw(
                    IS.DataFormatError(
                        "Zero-impedance branch $arc_key would join the terminals of two-terminal HVDC line $name (buses $terminal_a and $terminal_b) into one bus. Include $name in `irreducible_components` to keep its terminals apart, or fix the system data.",
                    ),
                )
            end
            continue
        end
        if bus_type_rank[to_no] > bus_type_rank[from_no]
            # Flip so the stronger bus type survives. Both ends are merged-group roots, so
            # a chain of merges ends on its strongest bus.
            from_no, to_no = to_no, from_no
        end

        _update_bus_maps!(
            nr.reverse_bus_search_map,
            nr.bus_reduction_map,
            to_no,
            from_no,
        )
        _merge_watch_lists!(guard, from_no, to_no)
        push!(nr.removed_arcs, arc_key)
    end
    nr.merged_bus_pairs = copy(nr.reverse_bus_search_map)
    return nr, skipped
end

const _MAX_LISTED_KEPT_ARCS = 10

# A zero-impedance arc that stays an arc adds a series admittance of at least the reduction's
# susceptance threshold (`1/min_x_eps` when `r == x == 0`) to its buses' diagonals, which the
# ComplexF32 Ybus stores to half a Float32 step at their magnitude. The DC matrices are
# Float64. `ybus` holds the narrowed diagonals of the merged network `merges`.
function _warn_kept_zero_impedance_arcs(
    ybus::Ybus,
    arcs::Vector{Tuple{Int, Int}},
    merges::NetworkReductionData,
)
    isempty(arcs) && return
    data = get_data(ybus)
    bus_lookup = get_bus_lookup(ybus)
    magnitude = 0.0
    for arc in arcs, bus in arc
        i = bus_lookup[get_mapped_bus_number(merges, bus)]
        magnitude = max(magnitude, Float64(abs(data[i, i])))
    end
    step = eps(Float32(magnitude)) / 2
    listed = join(
        (
            _describe_kept_arc(arc, _remap_pair(merges, arc)) for
            arc in first(arcs, _MAX_LISTED_KEPT_ARCS)
        ),
        ", ",
    )
    if length(arcs) > _MAX_LISTED_KEPT_ARCS
        listed *= " and $(length(arcs) - _MAX_LISTED_KEPT_ARCS) more"
    end
    @warn "$(length(arcs)) zero-impedance arc(s) stay arcs: $listed. Merging one would join the ends of a kept arc or the terminals of a two-terminal HVDC line. They are exact in the DC matrices, but the $(YBUS_ELTYPE) Ybus diagonal at their buses is accurate only to half a Float32 step at the diagonal's magnitude, eps(Float32(abs(Y[i, i])))/2: up to $step pu here."
    return
end

function _describe_kept_arc(arc::Tuple{Int, Int}, merged_arc::Tuple{Int, Int})
    arc == merged_arc && return string(arc)
    return "$arc ($merged_arc after the merge)"
end

# ZIBR is the first reduction applied, so only the direct and parallel branch maps are
# populated; series/3W arcs do not exist yet (3W arcs are transformers anyway). Iterating
# the maps gives the merge granularity directly (one entry per arc) and lets us examine
# each branch, matching PSS(e), instead of the summed Ybus entry.
function _zero_impedance_arc_keys(
    nrd::NetworkReductionData,
    reduction::ZeroImpedanceBranchReduction,
)
    susceptance_threshold = get_susceptance_threshold(reduction)
    # Match the substitute reactance used for `r == x == 0` branches during assembly,
    # so a branch's merge eligibility is judged against the admittance it contributed.
    min_x_eps = get_minimum_retained_impedance(reduction)
    resistance_tolerance = get_resistance_tolerance(reduction)
    arc_keys = Tuple{Int, Int}[]
    for branch_map in (get_direct_branch_map(nrd), get_parallel_branch_map(nrd))
        for (arc_key, br) in branch_map
            _is_zero_impedance_arc(
                br, susceptance_threshold, min_x_eps, resistance_tolerance) || continue
            push!(arc_keys, arc_key)
        end
    end
    # Sorted, so the merge order, and with it which arc of a blocked ring or chain keeps its
    # arc, does not depend on branch-map iteration order.
    return sort!(arc_keys)
end

# The bus pairs the merge must never join into one bus, in three ranges: the ends of each kept
# arc (`pairs[1:n_kept]`), the terminals of each two-terminal HVDC line included in
# `irreducible_components` (`pairs[n_kept+1:n_kept_hvdc]`), and the terminals of each other
# available two-terminal HVDC line (`pairs[n_kept_hvdc+1:end]`). Joining a pair of the first
# two ranges skips the merge; joining one of the third throws. `hvdc_lines` names the HVDC pairs, from `n_kept + 1` on.
# Only pairs with both ends in one zero-impedance group can be violated, so `pairs` holds just
# those. `watch` maps each merge root to the indices of the pairs with an end under it; a join
# checks the shorter of its two roots' lists, since a pair spanning both roots appears in both.
struct _MergeGuard
    pairs::Vector{Tuple{Int, Int}}
    n_kept::Int
    n_kept_hvdc::Int
    hvdc_lines::Vector{String}
    watch::Dict{Int, Vector{Int}}
end

# The HVDC pairs come from every available two-terminal HVDC line in `sys`, those whose
# terminal pair is in `kept_terminals` first. Lines match by terminal pair, so a line that
# `irreducible_components` does not include counts as included when an included line shares
# its terminals: a jumper that would join them skips instead of throwing, and the terminals
# stay apart either way.
function _MergeGuard(
    zero_impedance_arcs::Vector{Tuple{Int, Int}},
    kept_arcs::Set{Tuple{Int, Int}},
    sys::PSY.System,
    kept_terminals::Set{Tuple{Int, Int}},
)
    hvdc_pairs = [
        (PSY.get_name(hvdc), get_arc_tuple(PSY.get_arc(hvdc))) for
        hvdc in PSY.get_available_components(PSY.TwoTerminalHVDC, sys)
    ]
    pairs = Tuple{Int, Int}[]
    hvdc_lines = String[]
    watch = Dict{Int, Vector{Int}}()
    if isempty(kept_arcs) && isempty(hvdc_pairs)
        return _MergeGuard(pairs, 0, 0, hvdc_lines, watch)
    end
    parent = Dict{Int, Int}()
    for (a, b) in zero_impedance_arcs
        ra = _find_root!(parent, a)
        rb = _find_root!(parent, b)
        ra != rb && (parent[ra] = rb)
    end
    for pair in kept_arcs
        _push_guarded_pair!(pairs, watch, parent, pair)
    end
    n_kept = length(pairs)
    for (name, pair) in hvdc_pairs
        pair ∈ kept_terminals || continue
        _push_guarded_pair!(pairs, watch, parent, pair) && push!(hvdc_lines, name)
    end
    n_kept_hvdc = length(pairs)
    for (name, pair) in hvdc_pairs
        pair ∈ kept_terminals && continue
        _push_guarded_pair!(pairs, watch, parent, pair) && push!(hvdc_lines, name)
    end
    return _MergeGuard(pairs, n_kept, n_kept_hvdc, hvdc_lines, watch)
end

# Record `(a, b)` when both ends lie in one zero-impedance group; return whether it did.
function _push_guarded_pair!(
    pairs::Vector{Tuple{Int, Int}},
    watch::Dict{Int, Vector{Int}},
    parent::Dict{Int, Int},
    (a, b)::Tuple{Int, Int},
)
    a == b && return false
    (haskey(parent, a) && haskey(parent, b)) || return false
    _find_root!(parent, a) == _find_root!(parent, b) || return false
    push!(pairs, (a, b))
    push!(get!(Vector{Int}, watch, a), length(pairs))
    push!(get!(Vector{Int}, watch, b), length(pairs))
    return true
end

_is_kept_arc_pair(guard::_MergeGuard, ix::Int) = ix <= guard.n_kept
_is_kept_hvdc_pair(guard::_MergeGuard, ix::Int) = guard.n_kept < ix <= guard.n_kept_hvdc
_hvdc_line_name(guard::_MergeGuard, ix::Int) = guard.hvdc_lines[ix - guard.n_kept]

function _find_root!(parent::Dict{Int, Int}, x::Int)
    root = get!(parent, x, x)
    while root != parent[root]
        root = parent[root]
    end
    while x != root
        nxt = parent[x]
        parent[x] = root
        x = nxt
    end
    return root
end

const _NO_WATCH = Int[]

# The lowest index into `guard.pairs` of a pair that joining roots `a` and `b` would put in
# one bus; zero when there is none. The lowest index ranks a kept pair over a pair that throws,
# because the skip it causes leaves every pair spanning `a` and `b` apart.
function _blocking_pair_index(
    guard::_MergeGuard,
    nr::NetworkReductionData,
    a::Int,
    b::Int,
)
    watch_a = get(guard.watch, a, _NO_WATCH)
    watch_b = get(guard.watch, b, _NO_WATCH)
    shorter = watch_b
    if length(watch_a) <= length(watch_b)
        shorter = watch_a
    end
    blocking = 0
    for ix in shorter
        p, q = guard.pairs[ix]
        root_p = get(nr.reverse_bus_search_map, p, p)
        root_q = get(nr.reverse_bus_search_map, q, q)
        if (root_p == a && root_q == b) || (root_p == b && root_q == a)
            if iszero(blocking) || ix < blocking
                blocking = ix
            end
        end
    end
    return blocking
end

# After `removed` merged into `survivor`, the survivor's root watches both lists. The
# longer list absorbs the shorter, so `_NO_WATCH` is never the one appended to.
function _merge_watch_lists!(guard::_MergeGuard, survivor::Int, removed::Int)
    moving = pop!(guard.watch, removed, _NO_WATCH)
    isempty(moving) && return
    staying = get(guard.watch, survivor, _NO_WATCH)
    if length(staying) < length(moving)
        staying, moving = moving, staying
    end
    guard.watch[survivor] = append!(staying, moving)
    return
end

function _log_hvdc_skip(arc_key::Tuple{Int, Int}, terminals::Tuple{Int, Int}, name::String)
    @info "Zero-impedance arc $arc_key is not merged: merging it would join the terminals of two-terminal HVDC line $name (buses $(terminals[1]) and $(terminals[2]))." maxlog =
        20
    return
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
