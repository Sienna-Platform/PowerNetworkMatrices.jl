"""
    BranchOutageTable

Branch outages of the group `branch_outages` of a factor file. Read it with
`read_branch_outages(path)`. Build a `NetworkModification` from it with
`NetworkModification(table, type, name)`.

# Fields
- `rows`: for the key `(type, name)`, the islanding flag and the row range.
- `arc_index`, `delta_b`, `delta_shift`, `opened`: the arrays that the row ranges index.
- `opens_arc`: for each arc row, `true` when the outage of that one branch removes all
  admittance of the arc.
- `member`: for each arc row, the position of the tripped member in the parallel group of
  the arc. Zero when the arc is not a parallel group.
- `ids`: the id of each branch, mapped to its key `(type, name)`. Build a modification with
  `NetworkModification(table, id::Int)`.
- `n_arc`: the number of arcs in the file. Each `arc_index` is at most `n_arc`.
"""
struct BranchOutageTable
    rows::Dict{Tuple{String, String}, Tuple{Bool, UnitRange{Int}}}
    arc_index::Vector{Int}
    delta_b::Vector{Float64}
    delta_shift::Vector{Float64}
    opened::Vector{Int}
    opens_arc::Vector{Bool}
    member::Vector{Int}
    ids::Dict{Int, Tuple{String, String}}
    n_arc::Int
end

"Return the map from the key `(type, name)` to the islanding flag and the row range of `t`."
get_outage_rows(t::BranchOutageTable) = t.rows

"Return the map from the id of a branch to its key `(type, name)` in `t`."
get_outage_ids(t::BranchOutageTable) = t.ids

"Return the `opens_arc` column of `t`: `true` when the outage removes all admittance of the arc."
get_outage_opens_arc(t::BranchOutageTable) = t.opens_arc

"Return the `member` column of `t`: the position of the tripped member in the parallel group."
get_outage_member(t::BranchOutageTable) = t.member

function _check_row_values(
    group::String,
    arc_index::Vector{Int},
    delta_b::Vector{Float64},
    delta_shift::Vector{Float64},
    opened::Vector{Int},
    n_arc::Int,
)
    for (row, i) in enumerate(arc_index)
        1 <= i <= n_arc || error(
            "Factor file entry $group/arc_index has the value $i at row $row; " *
            "expected a value in 1:$n_arc.",
        )
    end
    for (row, b) in enumerate(delta_b)
        (isfinite(b) && !iszero(b) && abs(b) <= MAX_ARC_SUSCEPTANCE) || error(
            "Factor file entry $group/delta_b has the value $b in arc row $row. The value " *
            "must be finite, not zero, and at most $MAX_ARC_SUSCEPTANCE in magnitude.",
        )
    end
    for (row, x) in enumerate(delta_shift)
        isfinite(x) || error(
            "Factor file entry $group/delta_shift has the value $x at row $row; " *
            "the value must be finite.",
        )
    end
    for (row, x) in enumerate(opened)
        x >= 0 || error(
            "Factor file entry $group/opened has the value $x at row $row; " *
            "the value must not be negative.",
        )
    end
    return
end

function _check_row_ranges(
    group::String,
    starts::Vector{Int},
    lens::Vector{Int},
    n_rows::Int,
)
    for (k, s) in enumerate(starts)
        s >= 1 || error(
            "Factor file entry $group/start has the value $s at row $k; expected 1 or more.",
        )
        s <= n_rows + 1 || error(
            "Factor file entry $group/start has the value $s at row $k; " *
            "the group has $n_rows arc rows.",
        )
    end
    for (k, l) in enumerate(lens)
        l >= 0 || error(
            "Factor file entry $group/len has the value $l at row $k; " *
            "the value must not be negative.",
        )
        l <= n_rows || error(
            "Factor file entry $group/len has the value $l at row $k; " *
            "the group has $n_rows arc rows.",
        )
    end
    return
end

# An outage on an arc with zero susceptance divides by zero in the Woodbury factors.
function _check_outage_arcs(
    arc_index::Vector{Int},
    arc_susceptances::Vector{Float64},
)
    for (row, i) in enumerate(arc_index)
        iszero(arc_susceptances[i]) && error(
            "Factor file outage row $row is on arc $i, whose arc_susceptances entry is zero.",
        )
    end
    return
end

function _arc_modifications(
    arc_index::Vector{Int},
    delta_b::Vector{Float64},
    delta_shift::Vector{Float64},
    opened::Vector{Int},
    rows::Union{Vector{Int}, UnitRange{Int}},
)
    z = zero(YBUS_ELTYPE)
    return ArcModification[
        ArcModification(arc_index[i], delta_b[i], delta_shift[i], z, z, z, z, opened[i])
        for i in rows
    ]
end

"""
    NetworkModification(table::BranchOutageTable, type, name)
    NetworkModification(table::BranchOutageTable, keys::Vector{Tuple{String, String}})
    NetworkModification(table::BranchOutageTable, keys::Vector{Tuple{String, String}}, core::FactorCore)

Build the outage of one branch, or of several branches at once, from a
[`BranchOutageTable`](@ref). `type` is a `String`, for example
`"Line"`. The function groups the arc rows of all keys by arc:

  - If a row opens the whole arc, the arc gets the first such row only.
  - Two lines of one chain in a parallel group remove that chain one time.
  - The outage of more than one member of a parallel group needs `core`. The susceptance
    of a group is not the sum of the susceptances of its members, so the rows of the
    members do not add. If the members open the whole arc, the arc gets `-b`, where `b` is
    the arc susceptance in `core`. The function throws an error for the outage of more
    than one member that does not open the arc, and for any outage of more than one member
    without `core`.

The modification has no Ybus deltas and no shunt modifications. It serves the DC row
kernels only.
"""
function NetworkModification(table::BranchOutageTable, keys::Vector{Tuple{String, String}})
    arcs, by_arc, islanding = _rows_by_arc(table, keys)
    mods = ArcModification[]
    for arc in arcs
        rows = _combined_rows(table, by_arc[arc])
        length(rows) == 1 || error(
            "The outage $(_outage_label(keys)) trips $(length(rows)) members of the " *
            "parallel group on arc $arc. Pass the factor core to combine them.",
        )
        append!(mods, _table_arc_modifications(table, rows))
    end
    return NetworkModification(_outage_label(keys), mods, ShuntModification[], islanding)
end

function NetworkModification(
    table::BranchOutageTable,
    keys::Vector{Tuple{String, String}},
    core::FactorCore,
)
    arcs, by_arc, islanding = _rows_by_arc(table, keys)
    mods = ArcModification[]
    for arc in arcs
        rows = _combined_rows(table, by_arc[arc])
        if length(rows) == 1
            append!(mods, _table_arc_modifications(table, rows))
        else
            push!(mods, _group_outage(table, rows, core, keys))
        end
    end
    return NetworkModification(_outage_label(keys), mods, ShuntModification[], islanding)
end

_outage_label(keys::Vector{Tuple{String, String}}) = join((key[2] for key in keys), "+")

function _table_arc_modifications(table::BranchOutageTable, rows::Vector{Int})
    return _arc_modifications(
        table.arc_index, table.delta_b, table.delta_shift, table.opened, rows,
    )
end

# The shift injections of the members add, but their susceptance changes do not. Only the
# outage that opens the whole arc has a known susceptance change: the arc susceptance.
function _group_outage(
    table::BranchOutageTable,
    rows::Vector{Int},
    core::FactorCore,
    keys::Vector{Tuple{String, String}},
)
    arc = table.arc_index[first(rows)]
    opened = sum(table.opened[i] for i in rows)
    live = core.arc_live_members[arc]
    opened >= live || error(
        "The outage $(_outage_label(keys)) trips $opened of the $live members of the " *
        "parallel group on arc $arc and does not open the arc. The outage table cannot " *
        "combine these members, because the susceptance of a group is not the sum of " *
        "the susceptances of its members. Build the outage from the System instead.",
    )
    z = zero(YBUS_ELTYPE)
    return ArcModification(
        arc,
        -core.arc_susceptances[arc],
        sum(table.delta_shift[i] for i in rows),
        z, z, z, z,
        opened,
    )
end

# The arcs in the order of their first row, the rows of each arc, and the islanding flag.
function _rows_by_arc(table::BranchOutageTable, keys::Vector{Tuple{String, String}})
    if isempty(keys)
        error("An outage needs at least one branch key.")
    end
    allunique(keys) || error(
        "Duplicate branch key in outage: $(collect(Set(k for k in keys if count(==(k), keys) > 1))).",
    )
    by_arc = Dict{Int, Vector{Int}}()
    arcs = Int[]
    islanding = false
    for key in keys
        if !haskey(table.rows, key)
            error("Branch $(key[1]) $(key[2]) has no row in the outage table.")
        end
        is_islanding, range = table.rows[key]
        islanding |= is_islanding
        for i in range
            arc = table.arc_index[i]
            haskey(by_arc, arc) || push!(arcs, arc)
            push!(get!(by_arc, arc, Int[]), i)
        end
    end
    return arcs, by_arc, islanding
end

# `rows` holds the rows of one arc.
function _combined_rows(table::BranchOutageTable, rows::Vector{Int})
    for i in rows
        if table.opens_arc[i]
            return [i]
        end
    end
    return unique(i -> table.member[i], rows)
end

function NetworkModification(table::BranchOutageTable, type::String, name::String)
    return NetworkModification(table, [(type, name)])
end

"""
    NetworkModification(table::BranchOutageTable, id::Int)

Build the outage of the branch with the id `id`. The function throws an error if the table
has no row for `id`.
"""
function NetworkModification(table::BranchOutageTable, id::Int)
    haskey(table.ids, id) || error("Branch with id $id has no row in the outage table.")
    return NetworkModification(table, [table.ids[id]])
end

"""
    NetworkModification(table::BranchOutageTable, ids::Vector{Int})

Build the outage of the branches with the ids `ids`. The function throws an error if the
table has no row for an id.
"""
function NetworkModification(table::BranchOutageTable, ids::Vector{Int})
    return NetworkModification(table, _outage_keys(table, ids))
end

function _outage_keys(table::BranchOutageTable, ids::Vector{Int})
    branch_keys = Tuple{String, String}[]
    for id in ids
        haskey(table.ids, id) || error("Branch with id $id has no row in the outage table.")
        push!(branch_keys, table.ids[id])
    end
    return branch_keys
end

function _write_row_arrays(
    g::HDF5.Group,
    mods::Vector{NetworkModification},
    n_arc::Int,
)
    starts = Int[]
    lens = Int[]
    arc_index = Int[]
    delta_b = Float64[]
    delta_shift = Float64[]
    opened = Int[]
    for mod in mods
        push!(starts, length(arc_index) + 1)
        push!(lens, length(mod.arc_modifications))
        for m in mod.arc_modifications
            push!(arc_index, m.arc_index)
            push!(delta_b, m.delta_b)
            push!(delta_shift, m.delta_shift_injection)
            push!(opened, m.opened)
        end
    end
    _check_row_values(HDF5.name(g), arc_index, delta_b, delta_shift, opened, n_arc)
    g["start"] = starts
    g["len"] = lens
    g["arc_index"] = arc_index
    g["delta_b"] = delta_b
    g["delta_shift"] = delta_shift
    g["opened"] = opened
    return
end

"""
    write_branch_outages!(f::FactorFile, types, names, ids, mods, opens_arc, members, n_arc)

Write the group `branch_outages` of the factor file `f`. Row `i` of `types`, `names`, `ids` and
`mods` is one branch and its outage. `opens_arc` and `members` have one entry for each arc row
of `mods`, in order. `n_arc` is the number of arcs of the network. The function throws an
error if an arc row breaks a rule of the group, if an id or a key `(type, name)` repeats, or
if a row that does not open its arc has a member below 1.
The `is_islanding` vector stores the flag of each modification. It is set only for a fully
outaged three-winding transformer that isolates a real terminal bus, not for every outage that
splits the network; use `PowerMatricesCore.is_islanding` on the contingency for that.
"""
function write_branch_outages!(
    f::FactorFile,
    types::Vector{String},
    names::Vector{String},
    ids::Vector{Int},
    mods::Vector{NetworkModification},
    opens_arc::Vector{Bool},
    members::Vector{Int},
    n_arc::Int,
)
    _check_same_length(
        "branch_outages",
        "type" => types,
        "name" => names,
        "id" => ids,
        "is_islanding" => mods,
    )
    _check_same_length(
        "branch_outages arc rows",
        "arc_modifications" =>
            Base.OneTo(sum(m -> length(m.arc_modifications), mods; init = 0)),
        "opens_arc" => opens_arc,
        "member" => members,
    )
    _check_unique("branch_outages/id", ids)
    _check_unique("branch_outages/(type, name)", collect(zip(types, names)))
    _check_partial_members(opens_arc, members)
    g = HDF5.create_group(f, "branch_outages")
    _write_strings!(g, "type", types)
    _write_strings!(g, "name", names)
    g["id"] = ids
    g["is_islanding"] = [m.is_islanding for m in mods]
    _write_row_arrays(g, mods, n_arc)
    g["opens_arc"] = opens_arc
    g["member"] = members
    return
end

"""
    write_registered_outages!(f::FactorFile, ids, mods, n_arc)

Write the group `outages` of the factor file `f`. Row `i` of `ids` and `mods` is one
registered contingency. `n_arc` is the number of arcs of the network. The function throws an
error if an arc row breaks a rule of the group or if an id repeats.
The `is_islanding` vector stores the flag of each modification. It is set only for a fully
outaged three-winding transformer that isolates a real terminal bus, not for every outage that
splits the network; use `PowerMatricesCore.is_islanding` on the contingency for that.
"""
function write_registered_outages!(
    f::FactorFile,
    ids::Vector{Int},
    mods::Vector{NetworkModification},
    n_arc::Int,
)
    _check_same_length("outages", "id" => ids, "label" => mods)
    _check_unique("outages/id", ids)
    g = HDF5.create_group(f, "outages")
    g["id"] = ids
    _write_strings!(g, "label", String[m.label for m in mods])
    g["is_islanding"] = [m.is_islanding for m in mods]
    _write_row_arrays(g, mods, n_arc)
    return
end

# `extra` holds the arc-row columns that only one group stores. They join the length check.
function _read_row_arrays(
    g::HDF5.Group,
    n_arc::Int,
    budget::ReadBudget,
    extra::Pair{String, <:AbstractVector}...,
)
    starts = _read(g, "start", Vector{Int}, budget)
    lens = _read(g, "len", Vector{Int}, budget)
    arc_index = _read(g, "arc_index", Vector{Int}, budget)
    delta_b = _read(g, "delta_b", Vector{Float64}, budget)
    delta_shift = _read(g, "delta_shift", Vector{Float64}, budget)
    opened = _read(g, "opened", Vector{Int}, budget)
    _check_same_length("rows", "start" => starts, "len" => lens)
    _check_same_length(
        "arc rows",
        "arc_index" => arc_index,
        "delta_b" => delta_b,
        "delta_shift" => delta_shift,
        "opened" => opened,
        extra...,
    )
    _check_row_values(HDF5.name(g), arc_index, delta_b, delta_shift, opened, n_arc)
    n_rows = length(arc_index)
    _check_row_ranges(HDF5.name(g), starts, lens, n_rows)
    ranges = [s:(s + l - 1) for (s, l) in zip(starts, lens)]
    for (k, range) in enumerate(ranges)
        (isempty(range) || checkbounds(Bool, arc_index, range)) ||
            error(
                "Factor file row range $k ($range) is outside the $(length(arc_index)) arc rows.",
            )
    end
    # Overlapping ranges would let a small file allocate one vector per range and row.
    next = 1
    for k in eachindex(ranges)
        starts[k] == next || error(
            "Factor file row range $k starts at $(starts[k]); " *
            "ranges must be contiguous and ordered, so it must start at $next.",
        )
        next += lens[k]
    end
    next == n_rows + 1 || error(
        "Factor file row ranges cover $(next - 1) of the $n_rows arc rows.",
    )
    for (k, range) in enumerate(ranges)
        seen = Set{Int}()
        for row in range
            arc_index[row] in seen && error(
                "Factor file row range $k has the arc_index $(arc_index[row]) more than once, at row $row.",
            )
            push!(seen, arc_index[row])
        end
    end
    return ranges, (; arc_index, delta_b, delta_shift, opened)
end

# The outage readers do not build a `FactorCore`, so they read the arc susceptances.
function _read_arc_susceptances(f::FactorFile, budget::ReadBudget)
    arc_susceptances = _read(f, "arc_susceptances", Vector{Float64}, budget)
    n_arc = length(_read(f, "arc_from", Vector{Int}, budget))
    length(arc_susceptances) == n_arc || error(
        "Factor file entry arc_susceptances has $(length(arc_susceptances)) values for $n_arc arcs.",
    )
    return arc_susceptances
end

"""
    read_branch_outages(path::AbstractString) -> BranchOutageTable
    read_branch_outages(f::FactorFile) -> BranchOutageTable
    read_branch_outages(f::FactorFile, budget::ReadBudget, arc_susceptances::Vector{Float64}) -> BranchOutageTable

Read the group `branch_outages` of a factor file. The function does not factorize the
network. It throws an error if the file has no such group. The `type` of a key is a `String`
that the function does not interpret. The method with `budget` reads from an open handle and does
not read the arcs. `arc_susceptances` holds the susceptance of each arc of the network of the
file.
"""
function read_branch_outages(path::AbstractString)
    return open_factor_file(read_branch_outages, path)
end

function read_branch_outages(f::FactorFile)
    budget = ReadBudget(f)
    _check_hard_links(f)
    _check_format_version(HDF5.attributes(f), budget)
    return read_branch_outages(f, budget, _read_arc_susceptances(f, budget))
end

# A row that does not open its arc removes one group member, and the reader keys it by that
# member.
function _check_partial_members(opens_arc::Vector{Bool}, member::Vector{Int})
    for (row, m) in enumerate(member)
        opens_arc[row] || m >= 1 ||
            error(
                "Factor file entry branch_outages/member has the value $m at row $row, " *
                "a partial row; expected 1 or more.",
            )
    end
    return
end

function _check_has_outage_table(f::FactorFile)
    haskey(f, "branch_outages") || error(
        "File $(_location(f)) has no branch outage table. " *
        "The writer of the file did not add it.",
    )
    return
end

function read_branch_outages(
    f::FactorFile,
    budget::ReadBudget,
    arc_susceptances::Vector{Float64},
)
    _check_has_outage_table(f)
    g = _group(f, "branch_outages")
    n_arc = length(arc_susceptances)
    opens_arc = _read(g, "opens_arc", Vector{Bool}, budget)
    member = _read(g, "member", Vector{Int}, budget)
    ranges, arrays = _read_row_arrays(
        g,
        n_arc,
        budget,
        "opens_arc" => opens_arc,
        "member" => member,
    )
    _check_outage_arcs(arrays.arc_index, arc_susceptances)
    _check_partial_members(opens_arc, member)
    types = _read(g, "type", Vector{String}, budget)
    names = _read(g, "name", Vector{String}, budget)
    ids = _read(g, "id", Vector{Int}, budget)
    is_islanding = _read(g, "is_islanding", Vector{Bool}, budget)
    _check_same_length(
        "branch_outages",
        "start" => ranges,
        "type" => types,
        "name" => names,
        "id" => ids,
        "is_islanding" => is_islanding,
    )
    _check_unique("branch_outages/id", ids)
    _check_unique("branch_outages/(type, name)", collect(zip(types, names)))
    rows = Dict(zip(zip(types, names), zip(is_islanding, ranges)))
    id_keys = Dict(id => (t, n) for (id, t, n) in zip(ids, types, names))
    return BranchOutageTable(
        rows,
        arrays.arc_index,
        arrays.delta_b,
        arrays.delta_shift,
        arrays.opened,
        opens_arc,
        member,
        id_keys,
        n_arc,
    )
end

function _read_registered_outages!(
    f::FactorFile,
    cache::Dict{Int, ContingencySpec},
    arc_susceptances::Vector{Float64},
    budget::ReadBudget,
)
    g = _group(f, "outages")
    ranges, arrays = _read_row_arrays(g, length(arc_susceptances), budget)
    _check_outage_arcs(arrays.arc_index, arc_susceptances)
    ids = _read(g, "id", Vector{Int}, budget)
    labels = _read(g, "label", Vector{String}, budget)
    is_islanding = _read(g, "is_islanding", Vector{Bool}, budget)
    _check_same_length(
        "outages",
        "start" => ranges,
        "id" => ids,
        "label" => labels,
        "is_islanding" => is_islanding,
    )
    _check_unique("outages/id", ids)
    for (id, label, islanding, range) in zip(ids, labels, is_islanding, ranges)
        mods = _arc_modifications(
            arrays.arc_index,
            arrays.delta_b,
            arrays.delta_shift,
            arrays.opened,
            range,
        )
        cache[id] = ContingencySpec(
            id,
            NetworkModification(label, mods, ShuntModification[], islanding),
        )
    end
    return
end

"""
    read_registered_outages(path::AbstractString) -> Dict{Int, ContingencySpec}
    read_registered_outages(f::FactorFile) -> Dict{Int, ContingencySpec}

Read the group `outages` of a factor file: the registered contingencies, each under its id.
The result is empty if the file has no such group. The function does not factorize the
network. The modifications have no Ybus deltas and no shunt modifications. They serve the DC
row kernels only.
"""
function read_registered_outages(path::AbstractString)
    return open_factor_file(read_registered_outages, path)
end

function read_registered_outages(f::FactorFile)
    budget = ReadBudget(f)
    _check_hard_links(f)
    _check_format_version(HDF5.attributes(f), budget)
    cache = Dict{Int, ContingencySpec}()
    if haskey(f, "outages")
        _read_registered_outages!(f, cache, _read_arc_susceptances(f, budget), budget)
    end
    return cache
end
