"""
    branch_shares(table::BranchArcTable, outaged_rows::Vector{Int} = Int[]) -> Vector{Float64}

Return one value for each row of `table`: the share of the flow of its arc that the row
carries, with the sign of the frame of the row. The share is the derivative of
[`branch_flows`](@ref) with respect to the arc flow, so phase shifts do not change it.
A dead row has the share 0.0. A zero susceptance sum gives the share 0.0.
The rules for `outaged_rows` are the rules of `branch_flows`. The function throws an error
if a row of `outaged_rows` is out of range, or a series sum is zero.
"""
function branch_shares(
    table::BranchArcTable,
    outaged_rows::Vector{Int} = Int[],
)
    return _split_rows(
        _ShareRule(),
        table,
        zeros(length(table.kind)),
        ones(table.n_arc),
        outaged_rows,
    )
end

function _split_rule(
    ::_ShareRule,
    ::Int,
    sign::Int,
    b::Float64,
    ::Float64,
    b_sum::Float64,
    share::Float64,
)
    return _split_share(sign, b, b_sum, share)
end

function _split_share(sign::Int, b::Float64, b_sum::Float64, share::Float64)
    if iszero(b_sum)
        return 0.0
    end
    return sign * (b / b_sum) * share
end

function _row_arcs(table::BranchArcTable)
    n = length(table.kind)
    arcs = zeros(Int, n)
    for r in 1:n
        p = table.parent[r]
        if p < 0
            arcs[r] = -p
        else
            arcs[r] = arcs[p]
        end
    end
    return arcs
end

function _leaf_rows(table::BranchArcTable)
    rows = Dict{Tuple{Int, Int}, Int}()
    for r in eachindex(table.kind)
        if table.kind[r] <= 8
            rows[(table.id[r], max(table.kind[r] - 5, 0))] = r
        end
    end
    return rows
end

function _empty_outage_table(n_arc::Int)
    return BranchOutageTable(
        Dict{Tuple{String, String}, Tuple{Bool, UnitRange{Int}}}(),
        Int[],
        Float64[],
        Float64[],
        Int[],
        Bool[],
        Int[],
        Dict{Int, Tuple{String, String}}(),
        n_arc,
    )
end

"""
    BranchFactors

The data to answer queries by branch id from a factor file, without PowerSystems. Build it
with [`read_branch_factors`](@ref).

# Fields
- `core`: the `FactorCore` of the file.
- `branch_map`: the [`BranchArcTable`](@ref) of the file.
- `leaf_rows`: the row of the branch map for each key `(id, winding)`.
- `row_arcs`: the arc of each row of the branch map.
- `shares`: the [`branch_shares`](@ref) of the branch map without an outage.
- `outages`: the [`BranchOutageTable`](@ref) of the file. It is empty if `has_outages` is `false`.
- `has_outages`: `true` if the file holds a branch outage table.
- `bus_columns`: the column of the matrix for each bus number, including reduced buses.
- `dist_slack`: the distributed slack weights, normalized to the sum 1. Empty if the file holds none.
- `shift_injection`: the DC phase shift injection `b·α` of each arc, in system base.
- `registered`: the registered contingencies of the file, by outage id. It is empty if the file has no group `outages`.
- `arc_by_name`: the arc of each branch name `(type, name)`. It is empty if the file has no group `names`.
"""
struct BranchFactors{C <: FactorCore}
    core::C
    branch_map::BranchArcTable
    leaf_rows::Dict{Tuple{Int, Int}, Int}
    row_arcs::Vector{Int}
    shares::Vector{Float64}
    outages::BranchOutageTable
    has_outages::Bool
    bus_columns::Dict{Int, Int}
    dist_slack::Vector{Float64}
    shift_injection::Vector{Float64}
    registered::Dict{Int, ContingencySpec}
    arc_by_name::Dict{Tuple{String, String}, Int}
end

function _bus_columns(bus_axis::Vector{Int}, reverse_bus_map::Dict{Int, Int})
    axis_columns = Dict{Int, Int}()
    for (position, bus) in enumerate(bus_axis)
        axis_columns[bus] = position
    end
    columns = copy(axis_columns)
    for (from, to) in reverse_bus_map
        if haskey(axis_columns, to)
            columns[from] = axis_columns[to]
        end
    end
    return columns
end

# `HDF5.h5open(body, ...)` dispatches on `Function`.
struct _BranchFactorsReader{S <: Union{String, LinearSolverType}} <: Function
    linear_solver::S
end

function (r::_BranchFactorsReader)(f::FactorFile)
    return read_branch_factors(f; linear_solver = r.linear_solver)
end

"""
    read_branch_factors(path::AbstractString; linear_solver = _default_linear_solver()) -> BranchFactors
    read_branch_factors(f::FactorFile; linear_solver = _default_linear_solver()) -> BranchFactors

Read a factor file for queries by branch id. The function factorizes the network again with
`linear_solver`. It reads the branch map, and the branch outage table if the file has one.
It throws an error if the file has no branch map. It also throws an error if the file holds
distributed slack weights and the network has more than one reference bus. It throws an error
if a series chain of the branch map has a zero impedance sum. It throws an error if a reduced
bus of the file maps to a target that is not on the bus axis.
"""
function read_branch_factors(
    path::AbstractString;
    linear_solver::Union{String, LinearSolverType} = _default_linear_solver(),
)
    return open_factor_file(_BranchFactorsReader(linear_solver), path)
end

function read_branch_factors(
    f::FactorFile;
    linear_solver::Union{String, LinearSolverType} = _default_linear_solver(),
)
    budget = ReadBudget(f)
    arrays = read_factor_arrays(f, budget)
    _check_reduced_targets(f, arrays, budget)
    core = _factor_core(arrays; linear_solver = linear_solver)
    branch_map = read_branch_map(f, budget, length(get_arc_axis(core)))
    has_outages = haskey(f, "branch_outages")
    if has_outages
        outages = read_branch_outages(f, budget, arrays.arc_susceptances)
    else
        outages = _empty_outage_table(get_branch_arc_count(branch_map))
    end
    dist_slack = read_dist_slack(f, core, budget)
    if !isempty(dist_slack)
        _check_dist_slack_network(core)
        dist_slack = dist_slack ./ sum(dist_slack)
    end
    registered = Dict{Int, ContingencySpec}()
    if haskey(f, "outages")
        _read_registered_outages!(f, registered, arrays.arc_susceptances, budget)
    end
    return BranchFactors(
        core,
        branch_map,
        _leaf_rows(branch_map),
        _row_arcs(branch_map),
        branch_shares(branch_map),
        outages,
        has_outages,
        _bus_columns(get_bus_axis(core), arrays.reverse_bus_map),
        dist_slack,
        read_shift_injection(f, core, budget),
        registered,
        _arc_by_name(f, core, budget),
    )
end

function _arc_by_name(f::FactorFile, core::FactorCore, budget::ReadBudget)
    haskey(f, "names") || return Dict{Tuple{String, String}, Int}()
    arc_axis = get_arc_axis(core)
    arc_index = Dict{Tuple{Int, Int}, Int}(arc => i for (i, arc) in enumerate(arc_axis))
    names = _read_branch_names(f, arc_axis, budget)
    return Dict{Tuple{String, String}, Int}(
        key => arc_index[arc] for (key, arc) in names
    )
end

# For a file with the group `reduction`, the group reader checks the reduced-bus targets. A
# file without it can name no removed bus, so every target is on the bus axis.
function _check_reduced_targets(f::FactorFile, arrays::NamedTuple, budget::ReadBudget)
    bus_ax, arc_ax = arrays.axes[2], arrays.axes[1]
    if haskey(f, "reduction")
        read_reduction_records(f, bus_ax, arc_ax, arrays.reverse_bus_map, budget)
        return
    end
    bus_set = Set(bus_ax)
    for (from, to) in arrays.reverse_bus_map
        to in bus_set || error(
            "Factor file entry reduced_bus_to holds bus $to for the reduced bus $from, " *
            "which is not on the bus axis.",
        )
    end
    return
end

"Return the `FactorCore` of `x`."
get_core(x::BranchFactors) = x.core

"Return the bus numbers of the columns of the matrix of `x`."
get_bus_axis(x::BranchFactors) = get_bus_axis(x.core)

"Return `true` if the bus `number` has a column in the matrix of `x`."
has_bus_column(x::BranchFactors, number::Int) = haskey(x.bus_columns, number)

"""
    bus_column(x::BranchFactors, number::Int) -> Int

Return the column of the bus `number`. A reduced bus has the column of the bus that absorbed
it. For a bus that a Ward reduction removed, the column is the column of one boundary bus, so
the factor is an approximation. The function throws an error if the bus has no column.
"""
function bus_column(x::BranchFactors, number::Int)
    haskey(x.bus_columns, number) || error(
        "Bus $number has no column in the matrix. It is not a bus of the file, or a network reduction removed it.",
    )
    return x.bus_columns[number]
end

"""
    has_branch(x::BranchFactors, id::Int) -> Bool
    has_branch(x::BranchFactors, id::Int, w::Winding) -> Bool

Return `true` if the branch map of `x` has a row for the branch `id`. Use the first method for
a branch with two terminals. Use the second method for a circuit of a three-winding
transformer: `id` is the id of the transformer, and `w` is `PRIMARY`, `SECONDARY` or `TERTIARY`.
"""
has_branch(x::BranchFactors, id::Int) = haskey(x.leaf_rows, (id, 0))

has_branch(x::BranchFactors, id::Int, w::Winding) = haskey(x.leaf_rows, (id, Int(w)))

"""
    has_branch_outages(x::BranchFactors) -> Bool

Return `true` if the factor file of `x` holds a branch outage table.
"""
has_branch_outages(x::BranchFactors) = x.has_outages

"""
    has_dist_slack(x::BranchFactors) -> Bool

Return `true` if the factor file of `x` holds distributed slack weights. `branch_ptdf_row`
with a contingency throws an error when `is_islanding(c)` and `has_dist_slack(x)` are both
`true`.
"""
has_dist_slack(x::BranchFactors) = !isempty(x.dist_slack)

"""
    has_branch_outage(x::BranchFactors, id::Int) -> Bool

Return `true` if `id` has a row in the branch outage table of `x` and at least one row in the
branch map, so `id` can be part of a contingency. The result is `false` for every `id` if the
file has no table.
"""
function has_branch_outage(x::BranchFactors, id::Int)
    return haskey(get_outage_ids(x.outages), id) && !isempty(_branch_rows(x, id))
end

function _branch_rows(x::BranchFactors, id::Int)
    return [x.leaf_rows[(id, w)] for w in 0:3 if haskey(x.leaf_rows, (id, w))]
end

function _leaf_row(x::BranchFactors, id::Int)
    key = _branch_key(
        x.leaf_rows,
        id,
        "Branch with id $id has no row in the branch map. A network reduction removed it, or it is not in service.",
    )
    return x.leaf_rows[key]
end

function _leaf_row(x::BranchFactors, id::Int, winding::Int)
    haskey(x.leaf_rows, (id, winding)) || error(
        "Branch with id $id and winding $winding has no row in the branch map. A network reduction removed it, or it is not in service.",
    )
    return x.leaf_rows[(id, winding)]
end

"""
    get_leaf_arc(x::BranchFactors, id::Int) -> Int
    get_leaf_arc(x::BranchFactors, id::Int, w::Winding) -> Int

Return the index of the arc, in `get_arc_axis(x)`, that carries the branch `id`. The arc can
carry other branches in parallel or in series. Use the second method for a circuit of a
three-winding transformer. The function throws an error if the branch has no row in the
branch map.
"""
get_leaf_arc(x::BranchFactors, id::Int) = x.row_arcs[_leaf_row(x, id)]
get_leaf_arc(x::BranchFactors, id::Int, w::Winding) = x.row_arcs[_leaf_row(x, id, Int(w))]

"""
    get_arc_susceptance(x::BranchFactors, arc::Int) -> Float64

Return the DC susceptance of the arc `arc`, as the file stores it, in system base. It is
negative for an arc of negative reactance. Multiply by a phase angle in radians for the shift
injection of the arc.
"""
function get_arc_susceptance(x::BranchFactors, arc::Int)
    n_arc = length(x.core.arc_susceptances)
    1 <= arc <= n_arc || error("get_arc_susceptance: arc $arc is not in 1:$n_arc.")
    return x.core.arc_susceptances[arc] * x.core.arc_susceptance_signs[arc]
end

function _finish_row(x::BranchFactors, row::Vector{Float64}, share::Float64)
    dense = Vector{Float64}(apply_cutoff(get_cutoff(x.core), row))
    dense .*= share
    return dense
end

function _zero_row(x::BranchFactors)
    return zeros(length(get_bus_axis(x.core)))
end

"""
    branch_ptdf_row(x::BranchFactors, id::Int) -> Vector{Float64}
    branch_ptdf_row(x::BranchFactors, id::Int, w::Winding) -> Vector{Float64}

Return the sensitivity factors of the flow of the branch `id` to the injection at each bus,
in the order of `get_bus_axis(x)`. The row has the distributed slack of the file, if any, and
the cutoff of the core. The sign follows the frame of the branch. The function throws an
error if the branch has no row in the branch map. Use the first method for a branch with two
terminals. Use the second method for a circuit of a three-winding transformer: `w` is
`PRIMARY`, `SECONDARY` or `TERTIARY`.
"""
function branch_ptdf_row(x::BranchFactors, id::Int)
    return _branch_ptdf_row(x, _leaf_row(x, id))
end

function branch_ptdf_row(x::BranchFactors, id::Int, w::Winding)
    return _branch_ptdf_row(x, _leaf_row(x, id, Int(w)))
end

function _branch_ptdf_row(x::BranchFactors, r::Int)
    if iszero(x.shares[r])
        return _zero_row(x)
    end
    return _arc_ptdf_row(x, x.row_arcs[r]) .* x.shares[r]
end

function _arc_ptdf_row(x::BranchFactors, arc::Int)
    row = ptdf_row(x.core, arc)
    if has_dist_slack(x)
        apply_dist_slack!(row, x.core, x.dist_slack)
    end
    return Vector{Float64}(apply_cutoff(get_cutoff(x.core), row))
end

_leaf_map_rows(x::BranchFactors) = findall(<=(8), x.branch_map.kind)

"""
    get_branch_ids(x::BranchFactors) -> Vector{Int}

Return the id of each leaf row of the branch map of `x`, in row order. A leaf row is a row of
a branch with two terminals or of a winding of a three-winding transformer. An id repeats for
the windings of a three-winding transformer. The rows of the result of
[`branch_flows`](@ref) with a `BranchFactors` follow this order. See also
[`get_branch_windings`](@ref).
"""
get_branch_ids(x::BranchFactors) = x.branch_map.id[_leaf_map_rows(x)]

"""
    get_branch_windings(x::BranchFactors) -> Vector{Int}

Return the winding of each leaf row of the branch map of `x`, in the order of
[`get_branch_ids`](@ref). The value is 0 for a branch with two terminals and 1 to 3 for a
winding of a three-winding transformer.
"""
function get_branch_windings(x::BranchFactors)
    return max.(x.branch_map.kind[_leaf_map_rows(x)] .- 5, 0)
end

"""
    branch_flows(x::BranchFactors, bus_numbers::AbstractVector{Int}, injections::AbstractMatrix{Float64}) -> Matrix{Float64}

Calculate the DC flow of each leaf row of the branch map of `x` from bus injections. Row `i`
of the result is the leaf `(get_branch_ids(x)[i], get_branch_windings(x)[i])`. Column `t` is
the flow for column `t` of `injections`. Row `j` of `injections` is the bus
`bus_numbers[j]`. The values in and out are in system-base per unit.

`injections` holds the net injection at each bus of the bus axis. It includes the DC phase
shift injection pair of each arc: `+b·α` at the from bus and `−b·α` at the to bus, as the bus
balance of a PTDF model does. The PTDF rows include the distributed slack of the file, if
any, and the cutoff of the core.

`shift_injections` replaces the stored DC phase shift injection `b·α` of each arc. It is an
`n_arc × n_time` matrix in system base per unit, with one column for each column of
`injections`. The arc flow is then the PTDF product minus `shift_injections[arc, t]`. Use it
for a phase shifter whose angle changes with time. `nothing` keeps the stored value.

The function throws an error if `injections` does not have one row for each bus number, if a
bus number repeats, if `bus_numbers` is not the bus axis of `x` in some order, or if
`shift_injections` does not have the size `n_arc × n_time`.
See also the method of [`branch_flows`](@ref) with a `BranchArcTable` and arc flows.
"""
function branch_flows(
    x::BranchFactors,
    bus_numbers::AbstractVector{Int},
    injections::AbstractMatrix{Float64};
    shift_injections::Union{Nothing, AbstractMatrix{Float64}} = nothing,
)
    size(injections, 1) == length(bus_numbers) || error(
        "branch_flows: injections has $(size(injections, 1)) rows; expected " *
        "$(length(bus_numbers)), one for each bus number.",
    )
    positions = Dict{Int, Int}()
    for (j, b) in enumerate(bus_numbers)
        haskey(positions, b) && error("branch_flows: bus $b repeats in bus_numbers.")
        positions[b] = j
    end
    bus_ax = get_bus_axis(x)
    if Set(bus_numbers) != Set(bus_ax)
        extra = sort!(collect(setdiff(Set(bus_numbers), Set(bus_ax))))
        absent = sort!(collect(setdiff(Set(bus_ax), Set(bus_numbers))))
        error(
            "branch_flows: the bus numbers differ from the bus axis of the factor data. " *
            "Not on the bus axis: $extra. Missing from the input: $absent.",
        )
    end
    q = injections[[positions[b] for b in bus_ax], :]
    n_arc = length(x.shift_injection)
    if !isnothing(shift_injections) && size(shift_injections) != (n_arc, size(q, 2))
        error(
            "branch_flows: shift_injections has size $(size(shift_injections)); " *
            "expected $((n_arc, size(q, 2))), one row for each arc and one column for each " *
            "column of injections.",
        )
    end
    arc_flows = Matrix{Float64}(undef, n_arc, size(q, 2))
    # ponytail: one PTDF row solve per arc per call; cache arc rows if a caller loops over calls.
    for a in 1:n_arc
        shift = isnothing(shift_injections) ? x.shift_injection[a] : shift_injections[a, :]
        arc_flows[a, :] = vec(transpose(_arc_ptdf_row(x, a)) * q) .- shift
    end
    leaves = _leaf_map_rows(x)
    flows = Matrix{Float64}(undef, length(leaves), size(q, 2))
    for t in axes(q, 2)
        flows[:, t] = branch_flows(x.branch_map, arc_flows[:, t])[leaves]
    end
    return flows
end

"""
    BranchContingency

The outage of one or more branches, ready for [`branch_ptdf_row`](@ref). Build it with
[`branch_contingency`](@ref). A contingency is valid only with the `BranchFactors` that built it.

# Fields
- `woodbury`: the `WoodburyFactors` of the outage.
- `shares`: the [`branch_shares`](@ref) of the branch map with the tripped branches outaged.
- `branch_map`: the branch map of the `BranchFactors` that built the contingency.
"""
struct BranchContingency
    woodbury::WoodburyFactors
    shares::Vector{Float64}
    branch_map::BranchArcTable
end

function _check_owner(x::BranchFactors, c::BranchContingency)
    if c.branch_map !== x.branch_map
        error("The contingency belongs to another factor file.")
    end
    return
end

"""
    branch_contingency(x::BranchFactors, ids::Vector{Int}) -> BranchContingency

Build the outage of the branches `ids`. The function throws an error if the file has no
branch outage table, an id has no row in the outage table, or an id has no row in the
branch map. The vector `ids` must not be empty and must not repeat an id. The function
throws an error if the outage gives a series chain a zero impedance sum, or if it trips more
than one member of a parallel group and does not open the arc.
"""
function branch_contingency(x::BranchFactors, ids::Vector{Int})
    x.has_outages || error(
        "The factor file has no branch outage table, so a contingency by branch id is not available. The writer of the file did not add it.",
    )
    modification = NetworkModification(x.outages, _outage_keys(x.outages, ids), x.core)
    woodbury = compute_woodbury_factors(x.core, modification)
    outaged_rows = Int[]
    for id in ids
        rows = _branch_rows(x, id)
        isempty(rows) && error("Branch with id $id has no row in the branch map.")
        append!(outaged_rows, rows)
    end
    return BranchContingency(
        woodbury,
        branch_shares(x.branch_map, outaged_rows),
        x.branch_map,
    )
end

"Return `true` if the outage `c` splits the network into islands."
is_islanding(c::BranchContingency) = c.woodbury.is_islanding

"""
    branch_ptdf_row(x::BranchFactors, id::Int, c::BranchContingency) -> Vector{Float64}
    branch_ptdf_row(x::BranchFactors, id::Int, w::Winding, c::BranchContingency) -> Vector{Float64}

Return the sensitivity factors of the flow of the branch `id` after the outage `c`, in the
order of `get_bus_axis(x)`. The row of a tripped branch is zero. The function throws an
error in two cases. Case one: `c` belongs to another `BranchFactors`, or the branch has no row
in the branch map. Case two: `c` islands the network and the file holds a distributed slack.
Use the second method for a circuit of a three-winding transformer: `w` is `PRIMARY`,
`SECONDARY` or `TERTIARY`.
"""
function branch_ptdf_row(x::BranchFactors, id::Int, c::BranchContingency)
    _check_owner(x, c)
    return _branch_ptdf_row(x, _leaf_row(x, id), c)
end

function branch_ptdf_row(x::BranchFactors, id::Int, w::Winding, c::BranchContingency)
    _check_owner(x, c)
    return _branch_ptdf_row(x, _leaf_row(x, id, Int(w)), c)
end

function _branch_ptdf_row(x::BranchFactors, r::Int, c::BranchContingency)
    if has_dist_slack(x)
        _check_dist_slack_islanding(c.woodbury)
    end
    if iszero(c.shares[r])
        return _zero_row(x)
    end
    row = apply_woodbury_correction(x.core, x.row_arcs[r], c.woodbury)
    if has_dist_slack(x)
        apply_dist_slack!(row, x.core, x.dist_slack)
    end
    return _finish_row(x, row, c.shares[r])
end

"""
    RegisteredContingency

The Woodbury factors of one registered contingency of a [`BranchFactors`](@ref). Build it with
[`registered_contingency`](@ref).
"""
struct RegisteredContingency
    id::Int
    woodbury::WoodburyFactors
    branch_map::BranchArcTable
end

"Return the ids of the registered contingencies of `x`, in increasing order."
registered_outage_ids(x::BranchFactors) = sort!(collect(keys(x.registered)))

"Return `true` if `id` is a registered contingency of the factor file of `x`."
has_registered_outage(x::BranchFactors, id::Int) = haskey(x.registered, id)

"""
    registered_contingency(x::BranchFactors, outage_id::Int) -> RegisteredContingency

Build the registered contingency `outage_id` of the factor file. The function throws an error
if the file has no registered contingency with that id.
"""
function registered_contingency(x::BranchFactors, outage_id::Int)
    spec = get(x.registered, outage_id, nothing)
    spec === nothing && error(
        "Outage $outage_id is not a registered contingency of the factor file.",
    )
    return RegisteredContingency(
        outage_id,
        compute_woodbury_factors(x.core, spec.modification),
        x.branch_map,
    )
end

"Return `true` if the outage `c` splits the network into islands."
is_islanding(c::RegisteredContingency) = c.woodbury.is_islanding

function _check_arc(x::BranchFactors, arc::Int)
    n_arc = length(get_arc_axis(x.core))
    1 <= arc <= n_arc || error("Arc $arc is not in 1:$n_arc.")
    return
end

"""
    get_branch_arc(x::BranchFactors, type::AbstractString, name::AbstractString) -> Int

Return the arc of the branch of the given type and name. The name can be that of a merged
group of parallel circuits. The function throws an error if the file has no such name.
"""
function get_branch_arc(x::BranchFactors, type::AbstractString, name::AbstractString)
    arc = get(x.arc_by_name, (String(type), String(name)), 0)
    arc == 0 && error("The factor file has no branch $type \"$name\".")
    return arc
end

"""
    find_branch_arcs(x::BranchFactors, name::AbstractString) -> Vector{Pair{String, Int}}

Return the branch type and the arc of every branch named `name`, sorted by type. The name can
be that of a merged group of parallel circuits. The result is empty if no branch has the name,
and has more than one entry if two branch types share it. A merged group of parallel branches
of two types is listed under each type with the same arc.
"""
function find_branch_arcs(x::BranchFactors, name::AbstractString)
    found = Pair{String, Int}[
        type => arc for ((type, n), arc) in x.arc_by_name if n == name
    ]
    return sort!(found; by = first)
end

"""
    arc_ptdf_row(x::BranchFactors, arc::Int) -> Vector{Float64}

Return the sensitivity factors of the flow of the arc `arc`, in the order of
`get_bus_axis(x)`. The row is the arc's total flow, so a group of parallel circuits has one row.
"""
function arc_ptdf_row(x::BranchFactors, arc::Int)
    _check_arc(x, arc)
    return _arc_ptdf_row(x, arc)
end

"""
    post_contingency_arc_row(x::BranchFactors, arc::Int, c::RegisteredContingency) -> Vector{Float64}

Return the sensitivity factors of the flow of the arc `arc` after the outage `c`, in the order of
`get_bus_axis(x)`. The function throws an error if `c` belongs to another `BranchFactors`, or if
`c` islands the network and the file holds a distributed slack.
"""
function post_contingency_arc_row(x::BranchFactors, arc::Int, c::RegisteredContingency)
    c.branch_map === x.branch_map || error("The contingency belongs to another factor file.")
    _check_arc(x, arc)
    if has_dist_slack(x)
        _check_dist_slack_islanding(c.woodbury)
    end
    row = apply_woodbury_correction(x.core, arc, c.woodbury)
    if has_dist_slack(x)
        apply_dist_slack!(row, x.core, x.dist_slack)
    end
    return Vector{Float64}(apply_cutoff(get_cutoff(x.core), row))
end
