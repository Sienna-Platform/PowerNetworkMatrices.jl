# The names table maps a type name to a PSY type through this fixed table. The reader never
# looks a file string up in a module, so a file cannot name an arbitrary binding.
const FACTOR_FILE_BRANCH_TYPES = Dict{String, DataType}(
    string(nameof(T)) => T for T in (
        PSY.Line,
        PSY.TwoWindingTransformer,
        PSY.ThreeWindingTransformer,
        PSY.DiscreteControlledACBranch,
        PSY.GenericArcImpedance,
        PSY.SeriesCompensator,
    )
)

function _branch_type(name::String, path::String)
    haskey(FACTOR_FILE_BRANCH_TYPES, name) ||
        error("Factor file entry $path holds the unknown branch type \"$name\".")
    return FACTOR_FILE_BRANCH_TYPES[name]
end

function _branch_type_name(::Type{T}) where {T}
    name = string(nameof(T))
    haskey(FACTOR_FILE_BRANCH_TYPES, name) ||
        error("Branch type $T has no entry in FACTOR_FILE_BRANCH_TYPES.")
    return name
end

function _write_reduction!(
    f::FactorFile,
    nr::NetworkReductionData,
    bus_ax::Vector{Int},
    arc_ax::Vector{Tuple{Int, Int}},
)
    rec = _reduction_records(nr)
    write_reduction_records!(f, rec, bus_ax, arc_ax, get_reverse_bus_search_map(nr))
    return
end

function _read_reduction(
    f::FactorFile,
    bus_ax::Vector{Int},
    arc_ax::Vector{Tuple{Int, Int}},
    reduced::Dict{Int, Int},
    budget::ReadBudget,
)
    rec = read_reduction_records(f, bus_ax, arc_ax, reduced, budget)
    bus_reduction_map = Dict{Int, Set{Int}}(b => Set{Int}() for b in bus_ax)
    for (from, root) in reduced
        push!(get!(bus_reduction_map, root, Set{Int}()), from)
    end
    for bus in rec.removed_buses
        delete!(bus_reduction_map, bus)
    end
    boundary = Dict{Int, Set{Tuple{Int, Int}}}()
    for (bus, from, to) in zip(rec.boundary_bus, rec.boundary_from, rec.boundary_to)
        push!(get!(boundary, bus, Set{Tuple{Int, Int}}()), (from, to))
    end
    removed_arcs = collect(zip(rec.removed_arc_from, rec.removed_arc_to))
    return NetworkReductionData(;
        irreducible_buses = Set(rec.irreducible_buses),
        bus_reduction_map = bus_reduction_map,
        reverse_bus_search_map = reduced,
        removed_buses = Set(rec.removed_buses),
        removed_arcs = Set(removed_arcs),
        merged_bus_pairs = Dict{Int, Int}(zip(rec.merged_from, rec.merged_to)),
        removed_arc_to_surviving_bus = Dict{Tuple{Int, Int}, Int}(
            zip(zip(rec.survivor_from, rec.survivor_to), rec.survivor_bus),
        ),
        boundary_bus_to_removed_arcs = boundary,
        removed_arc_reduction = Dict{Tuple{Int, Int}, Int}(
            zip(removed_arcs, rec.removed_arc_code),
        ),
        removed_arc_composite = Dict{Tuple{Int, Int}, Tuple{Int, Int}}(
            a => (rec.composite_from[i], rec.composite_to[i]) for
            (i, a) in enumerate(removed_arcs) if
            rec.removed_arc_code[i] == REDUCTION_CODE_DEGREE_TWO
        ),
        reduction_codes = copy(rec.applied),
    )
end

function _write_factor_core(
    f::FactorFile,
    core::VirtualFactorCore,
    dist_slack::Vector{Float64},
)
    holds_components(core) || error(
        "Cannot write a matrix that was restored from a factor file: it has no " *
        "reduction maps. Write the factor file from the matrix built on the system.",
    )
    nr = get_network_reduction_data(core)
    arc_ax, bus_ax = core.axes
    write_factor_core(
        f,
        core;
        shift_injection = Float64[arc_dc_shift_injection(nr, arc) for arc in arc_ax],
        dist_slack = dist_slack,
        ref_bus_positions = get_ref_bus_position(core),
        reverse_bus_map = get_reverse_bus_search_map(nr),
    )

    types = String[]
    names = String[]
    from = Int[]
    to = Int[]
    for (T, entries) in get_name_to_arc_maps(get_branch_catalog(core))
        for (name, arc) in entries
            push!(types, _branch_type_name(T))
            push!(names, name)
            push!(from, arc[1])
            push!(to, arc[2])
        end
    end
    write_branch_names!(f, types, names, from, to)

    _write_branch_map!(f, _build_branch_arc_table(nr, arc_ax))
    _write_reduction!(f, nr, bus_ax, arc_ax)
    return
end

_dist_slack(mat::VirtualPTDF) = get_dist_slack(mat)
_dist_slack(::VirtualMODF) = Float64[]

function _write_factor_data!(f::FactorFile, mat::Union{VirtualPTDF, VirtualMODF})
    _write_factor_core(f, get_core(mat), _dist_slack(mat))
    _write_registered_outages(f, mat)
    return
end

# Callable for `HDF5.h5open`, which accepts a `Function` as its first argument.
struct _FactorDataWriter{M <: Union{VirtualPTDF, VirtualMODF}, S} <: Function
    mat::M
    sys::S
    outages::Bool
end

_FactorDataWriter(mat::Union{VirtualPTDF, VirtualMODF}) =
    _FactorDataWriter(mat, (), true)

function (w::_FactorDataWriter{M, Tuple{}})(f::FactorFile) where {M}
    _write_factor_data!(f, w.mat)
    return
end

function (w::_FactorDataWriter{M, PSY.System})(f::FactorFile) where {M}
    _write_factor_data!(f, w.mat, w.sys; outages = w.outages)
    return
end

"""
    to_hdf5(mat::Union{VirtualPTDF, VirtualMODF}, filename; force = false)

Write the factor data of `mat` to the factor file `filename`, an HDF5 file. The file holds the arrays that
[`from_hdf5`](@ref) needs to rebuild the matrix without a `System`. The function does not
write cached rows. A `VirtualMODF` writes an empty `dist_slack` dataset. A `VirtualMODF` also
writes its registered contingencies. The function writes a temporary file and moves it to
`filename` when the write succeeds, so a failed write does not change an existing file. If
the file exists and `force` is `false`, the function throws an error and never replaces the
file. If `force` is `true` and `filename` is a symbolic link, the function replaces the link
and does not write through it.
"""
function to_hdf5(
    mat::Union{VirtualPTDF, VirtualMODF},
    filename::AbstractString;
    force::Bool = false,
)
    return _write_factor_file_atomically(_FactorDataWriter(mat), filename, force)
end

_outage_key(branch::PSY.ACTransmission) =
    (_branch_type_name(typeof(branch)), PSY.get_name(branch))

# The members that `NetworkModification(mat, branch)` classifies through the reverse maps.
_outage_members(branch::PSY.ACTransmission) = PSY.ACTransmission[branch]

function _outage_members(trf::PSY.ThreeWindingTransformer)
    windings = PSY.ACTransmission[
        ThreeWindingTransformerCircuit(trf, circuit, i) for
        (i, circuit) in enumerate(PSY.get_circuits(trf))
    ]
    return filter(get_equivalent_available, windings)
end

# `_write_branch_outages` rejects a branch that leaves a series chain partly in service, so every
# series or direct row removes its arc.
_opens_arc(::Val{:parallel}) = false
_opens_arc(::Val) = true

# The position of the tripped member in its parallel group. Zero on an arc that is not a
# parallel group.
_group_member(::NetworkReductionData, ::Val, ::Tuple{Int, Int}, ::PSY.ACTransmission) = 0
function _group_member(
    nr::NetworkReductionData,
    ::Val{:parallel},
    arc::Tuple{Int, Int},
    branch::PSY.ACTransmission,
)
    bp = nr.parallel_branch_map[arc]
    member = _outaged_group_member(bp, branch)
    return findfirst(m -> m === member, bp.branches)::Int
end

# The number of members of the parallel group on the arc. Zero on an arc that is not a
# parallel group.
_group_size(::NetworkReductionData, ::Val, ::Tuple{Int, Int}) = 0
_group_size(nr::NetworkReductionData, ::Val{:parallel}, arc::Tuple{Int, Int}) =
    length(nr.parallel_branch_map[arc].branches)

# For each arc row of `mod`: `true` when the outage of `branch` removes all admittance of
# that arc, the position of the tripped member in the parallel group of that arc, and `true`
# when the row leaves its chain partly in service (its opened count differs from the number of
# distinct tripped members). An outage that trips every member of a group removes the whole arc.
function _arc_row_flags(
    mat::Union{VirtualPTDF, VirtualMODF},
    branch::PSY.ACTransmission,
    mod::NetworkModification,
)
    nr = get_network_reduction_data(mat)
    arc_lookup = get_arc_lookup(mat)
    by_arc = Dict{Int, Tuple{Bool, Int}}()
    tripped = Dict{Int, Set{Int}}()
    sizes = Dict{Int, Int}()
    for member in _outage_members(branch)
        tag, arc = _resolve_branch_arc(nr, member)
        if tag === :not_found
            continue
        end
        ix = arc_lookup[arc]
        position = _group_member(nr, Val(tag), arc, member)
        get!(by_arc, ix) do
            (_opens_arc(Val(tag)), position)
        end
        push!(get!(Set{Int}, tripped, ix), position)
        sizes[ix] = _group_size(nr, Val(tag), arc)
    end
    for (ix, positions) in tripped
        if length(positions) == sizes[ix]
            by_arc[ix] = (true, last(by_arc[ix]))
        end
    end
    flags = Tuple{Bool, Int}[]
    partial = Bool[]
    for m in mod.arc_modifications
        if !haskey(by_arc, m.arc_index)
            error(
                "Arc row $(m.arc_index) of the outage of $(PSY.get_name(branch)) matches no member of the outage.",
            )
        end
        push!(flags, by_arc[m.arc_index])
        push!(partial, m.opened != length(tripped[m.arc_index]))
    end
    return first.(flags), last.(flags), partial
end

_is_absorbed(nr::NetworkReductionData, branch::PSY.ACTransmission) =
    _resolve_branch_arc(nr, branch)[1] === :not_found

function _is_absorbed(nr::NetworkReductionData, trf::PSY.ThreeWindingTransformer)
    return all(m -> _resolve_branch_arc(nr, m)[1] === :not_found, _outage_members(trf))
end

_skippable(::UnsupportedOutageError) = true
_skippable(::Any) = false

# An arc with zero susceptance has no DC effect, so its outage has no arc row.
function _drop_zero_susceptance_arcs(mod::NetworkModification)
    kept = ArcModification[m for m in mod.arc_modifications if !iszero(m.delta_b)]
    if length(kept) == length(mod.arc_modifications)
        return mod
    end
    return NetworkModification(
        mod.label,
        kept,
        ShuntModification[m for m in mod.shunt_modifications],
        mod.is_islanding,
    )
end

const _MAX_REJECTION_LINES = 10

function _rejection_summary(rejected::Vector{Pair{String, String}})
    counts = DataStructures.counter(last.(rejected))
    ranked = sort!(collect(counts); by = p -> (-last(p), first(p)))
    lines = ["$(n) x $(msg)" for (msg, n) in first(ranked, _MAX_REJECTION_LINES)]
    if length(ranked) > _MAX_REJECTION_LINES
        push!(lines, "and $(length(ranked) - _MAX_REJECTION_LINES) more")
    end
    return join(lines, "\n")
end

function _write_branch_outages(
    f::FactorFile,
    mat::Union{VirtualPTDF, VirtualMODF},
    sys::PSY.System,
)
    nr = get_network_reduction_data(mat)
    keys_ = Tuple{String, String}[]
    ids = Int[]
    opens_arc = Bool[]
    members = Int[]
    mods = NetworkModification[]
    absorbed = String[]
    rejected = Pair{String, String}[]
    zero_susceptance = String[]
    partial_zero = String[]
    for branch in PSY.get_components(PSY.ACTransmission, sys)
        if _is_absorbed(nr, branch)
            push!(absorbed, PSY.get_name(branch))
            continue
        end
        mod = try
            NetworkModification(mat, branch)
        catch e
            _skippable(e) || rethrow()
            push!(rejected, PSY.get_name(branch) => sprint(showerror, e))
            continue
        end
        all_flags, all_positions, partial = _arc_row_flags(mat, branch, mod)
        if any(partial)
            push!(
                rejected,
                PSY.get_name(
                    branch,
                ) => "The branch outage table has no row for a branch that leaves its series chain partly in service.",
            )
            continue
        end
        full_mod = mod
        mod = _drop_zero_susceptance_arcs(full_mod)
        kept = [!iszero(m.delta_b) for m in full_mod.arc_modifications]
        if isempty(mod.arc_modifications)
            push!(zero_susceptance, PSY.get_name(branch))
            continue
        end
        if length(mod.arc_modifications) < length(full_mod.arc_modifications)
            push!(partial_zero, PSY.get_name(branch))
        end
        push!(mods, mod)
        push!(keys_, _outage_key(branch))
        push!(ids, IS.get_id(branch))
        append!(opens_arc, all_flags[kept])
        append!(members, all_positions[kept])
    end
    if !isempty(absorbed)
        @warn "$(length(absorbed)) branches are in no reduction map of the matrix (a network reduction absorbed them, or they are not in service). First: $(first(absorbed))"
    end
    if !isempty(rejected)
        @warn "$(length(rejected)) branches have no outage row because NetworkModification rejected them, or because the outage leaves a series chain partly in service. First: $(first(first(rejected))).\n$(_rejection_summary(rejected))"
    end
    if !isempty(zero_susceptance)
        @warn "$(length(zero_susceptance)) branches have no outage row because their susceptance is zero, so an outage has no DC effect: $(join(first(zero_susceptance, _MAX_REJECTION_LINES), ", "))"
    end
    if !isempty(partial_zero)
        @warn "$(length(partial_zero)) branches have no row for their zero-susceptance arcs, which have no DC effect. The other arcs keep their rows: $(join(first(partial_zero, _MAX_REJECTION_LINES), ", "))"
    end
    write_branch_outages!(
        f,
        first.(keys_),
        last.(keys_),
        ids,
        mods,
        opens_arc,
        members,
        length(first(get_core(mat).axes)),
    )
    return
end

_write_registered_outages(::FactorFile, ::VirtualPTDF) = nothing

function _write_registered_outages(f::FactorFile, mat::VirtualMODF)
    registered = @lock get_core(mat).solver_lock copy(get_registered_contingencies(mat))
    if isempty(registered)
        return
    end
    ids = sort!(collect(keys(registered)))
    mods = NetworkModification[]
    dropped = String[]
    for id in ids
        full_mod = registered[id].modification
        mod = _drop_zero_susceptance_arcs(full_mod)
        if length(mod.arc_modifications) < length(full_mod.arc_modifications)
            push!(dropped, full_mod.label)
        end
        push!(mods, mod)
    end
    if !isempty(dropped)
        @warn "$(length(dropped)) registered outages have no row for their zero-susceptance arcs, which have no DC effect. Each outage keeps its id and label: $(join(first(dropped, _MAX_REJECTION_LINES), ", "))"
    end
    write_registered_outages!(f, ids, mods, length(first(get_core(mat).axes)))
    return
end

"""
    to_hdf5(mat::Union{VirtualPTDF, VirtualMODF}, filename, sys::PSY.System; force = false, outages = true)

Write the factor data of `mat` as the method without `sys` does. Also write the group
`branch_reduction` with the [`BranchReductionTable`](@ref) of every AC branch of `sys`. If `outages`
is `true`, also write the group
`branch_outages` with one row for each branch of `sys` that `NetworkModification(mat, branch)`
accepts, so `from_hdf5(BranchOutageTable, filename)` can build outages by name. A branch that
is in no reduction map of the matrix has no row (a network reduction absorbed it, or it is not
in service). A branch that `NetworkModification` rejects with an `UnsupportedOutageError` has no row.
A branch whose outage leaves a member of a series chain partly in service has no row either.
A branch whose arcs all have zero susceptance has no row either, because its outage has no DC effect.
A branch with some zero-susceptance arcs (a three-winding transformer) has rows for the other arcs only.
The function logs one warning for each case with the count. The warning for rejected branches
also lists the first branch and each distinct message with its count, at most 10 lines. Any other
exception propagates. A `VirtualMODF` also writes the group `outages` with the registered
contingencies. The function writes the file atomically. If `force` is `true` and `filename` is
a symbolic link, the function replaces the link and does not write through it.
"""
function to_hdf5(
    mat::Union{VirtualPTDF, VirtualMODF},
    filename::AbstractString,
    sys::PSY.System;
    force::Bool = false,
    outages::Bool = true,
)
    return _write_factor_file_atomically(
        _FactorDataWriter(mat, sys, outages),
        filename,
        force,
    )
end

function _write_factor_data!(
    f::FactorFile,
    mat::Union{VirtualPTDF, VirtualMODF},
    sys::PSY.System;
    outages::Bool,
)
    _write_factor_core(f, get_core(mat), _dist_slack(mat))
    _write_branch_reduction!(f, BranchReductionTable(mat, sys))
    if outages
        _write_branch_outages(f, mat, sys)
    end
    _write_registered_outages(f, mat)
    return
end

function _check_group_has_no_factor_data(g::HDF5.Group)
    if haskey(HDF5.attributes(g), "format_version")
        error(
            "Group $(HDF5.name(g)) in $(HDF5.filename(g)) already holds factor data. " *
            "Write the factor data into an empty group.",
        )
    end
    return
end

"""
    to_hdf5(mat::Union{VirtualPTDF, VirtualMODF}, g::HDF5.Group) -> HDF5.Group
    to_hdf5(mat::Union{VirtualPTDF, VirtualMODF}, g::HDF5.Group, sys::PSY.System; outages = true) -> HDF5.Group

Write the factor data of `mat` into the empty group `g` of an open HDF5 file, as the path
method writes a file. The format version and the other root attributes sit on `g`. The
function does not write a temporary file, so the caller must remove a group after a failed
write. The function throws an error if `g` already holds factor data. The function returns `g`.
"""
function to_hdf5(mat::Union{VirtualPTDF, VirtualMODF}, g::HDF5.Group)
    _check_group_has_no_factor_data(g)
    _FactorDataWriter(mat)(g)
    return g
end

function to_hdf5(
    mat::Union{VirtualPTDF, VirtualMODF},
    g::HDF5.Group,
    sys::PSY.System;
    outages::Bool = true,
)
    _check_group_has_no_factor_data(g)
    _FactorDataWriter(mat, sys, outages)(g)
    return g
end

"""
    from_hdf5(::Type{BranchOutageTable}, filename) -> BranchOutageTable
    from_hdf5(::Type{BranchOutageTable}, f::PMC.FactorFile) -> BranchOutageTable

Read the branch outage table from a file that `to_hdf5(mat, filename, sys)` wrote. The
function throws an error if the file has no such table.
"""
function from_hdf5(::Type{BranchOutageTable}, filename::AbstractString)
    return open_factor_file(_read_outage_table, filename)
end

function from_hdf5(::Type{BranchOutageTable}, f::FactorFile)
    table = read_branch_outages(f)
    for (type, _) in keys(get_outage_rows(table))
        _branch_type(type, "branch_outages/type")
    end
    return table
end

_read_outage_table(f::FactorFile) = from_hdf5(BranchOutageTable, f)

# Callable for `open_factor_file` that passes keywords to a handle reader.
struct _FromHDF5Reader{T, K <: NamedTuple} <: Function
    type::Type{T}
    kwargs::K
end

(r::_FromHDF5Reader)(f::FactorFile) = from_hdf5(r.type, f; r.kwargs...)

"""
    from_hdf5(::Type{BranchArcTable}, filename) -> BranchArcTable
    from_hdf5(::Type{BranchArcTable}, f::PMC.FactorFile) -> BranchArcTable

Read the `branch_map` group from a file that [`to_hdf5`](@ref) wrote. The function throws an
error if the format version is not 1, the group is missing, or a column breaks a rule of
the table.
"""
function from_hdf5(::Type{BranchArcTable}, filename::AbstractString)
    return open_factor_file(_read_arc_table, filename)
end

from_hdf5(::Type{BranchArcTable}, f::FactorFile) = read_branch_map(f)

_read_arc_table(f::FactorFile) = from_hdf5(BranchArcTable, f)

function _read_factor_core(f::FactorFile, budget::ReadBudget; linear_solver::String)
    arrays = read_factor_arrays(f, budget)
    arc_ax, bus_ax = arrays.axes
    nrd = _read_reduction(f, bus_ax, arc_ax, arrays.reverse_bus_map, budget)
    name_to_arc = NAME_TO_ARC()
    for ((t, n), arc) in _read_branch_names(f, arc_ax, budget)
        T = _branch_type(t, "names/type")
        entries = get!(name_to_arc, T) do
            DataStructures.SortedDict{String, ARC_ENTRY}()
        end
        entries[n] = arc
    end

    return VirtualFactorCore(
        arrays.arc_susceptances,
        arrays.ref_bus_positions,
        arrays.axes,
        arrays.subnetwork_axes,
        arrays.arc_live_members,
        BranchCatalog(nrd, name_to_arc);
        linear_solver = linear_solver,
        tol = arrays.tol,
        system_uuid = arrays.system_uuid,
    )
end

"""
    from_hdf5(::Type{VirtualPTDF}, filename; linear_solver, max_cache_size, persistent_arcs) -> VirtualPTDF
    from_hdf5(::Type{VirtualPTDF}, f::PMC.FactorFile; linear_solver, max_cache_size, persistent_arcs) -> VirtualPTDF

Read a `VirtualPTDF` from a file that [`to_hdf5`](@ref) wrote. The function does not need a
`System`. It factorizes the ABA matrix again with `linear_solver` and resolves the stored
`tol` as a fresh build does. The file holds no cache settings. `max_cache_size` and
`persistent_arcs` have the same meaning as in the `VirtualPTDF` constructor.

The restored matrix has no components and no reduction maps. `NetworkModification(mat, branch)`,
`NetworkModification(mat, arc)` and `NetworkModification(mat, sys, outage)` throw an error.
`get_branch_susceptances_by_arc` and `to_hdf5` throw an error. `mat[name, bus]` does not work.
Its `ReductionContainer` holds no Ybus build configuration: `get_closed_switches`,
`get_reduction_exempt_buses`, `get_user_kept_arcs`, `get_user_kept_branches` and
`get_user_kept_hvdc_terminals` return empty sets whatever the source matrix held. Use
`holds_components` on its core to tell a restored matrix from one built on a `System`.
The function throws an error if the format version of the file is not 1.
"""
function from_hdf5(
    ::Type{VirtualPTDF},
    filename::AbstractString;
    linear_solver::String = _default_linear_solver(),
    max_cache_size::Int = MAX_CACHE_SIZE_MiB,
    persistent_arcs::Vector{Tuple{Int, Int}} = Vector{Tuple{Int, Int}}(),
)
    reader = _FromHDF5Reader(
        VirtualPTDF,
        (; linear_solver, max_cache_size, persistent_arcs),
    )
    return open_factor_file(reader, filename)
end

function from_hdf5(
    ::Type{VirtualPTDF},
    f::FactorFile;
    linear_solver::String = _default_linear_solver(),
    max_cache_size::Int = MAX_CACHE_SIZE_MiB,
    persistent_arcs::Vector{Tuple{Int, Int}} = Vector{Tuple{Int, Int}}(),
)
    budget = ReadBudget(f)
    core = _read_factor_core(f, budget; linear_solver = linear_solver)
    bus_ax = core.axes[2]
    weights = read_dist_slack(f, core, budget)
    dist_slack =
        Dict{Int, Float64}(bus_ax[i] => w for (i, w) in enumerate(weights) if !iszero(w))
    return VirtualPTDF(
        core;
        dist_slack = dist_slack,
        max_cache_size = max_cache_size,
        persistent_arcs = persistent_arcs,
    )
end

"""
    from_hdf5(::Type{VirtualMODF}, filename; linear_solver, max_cache_size, max_base_solve_cache_bytes) -> VirtualMODF
    from_hdf5(::Type{VirtualMODF}, f::PMC.FactorFile; linear_solver, max_cache_size, max_base_solve_cache_bytes) -> VirtualMODF

Read a `VirtualMODF` from a file that [`to_hdf5`](@ref) wrote. If the file has the group
`outages`, the restored matrix has those registered contingencies. Their modifications serve
the DC row kernels only. The file holds no cache settings. `max_cache_size` and
`max_base_solve_cache_bytes` have the same meaning as in the `VirtualMODF` constructor. The
restored matrix has the same limits as a restored `VirtualPTDF`: `NetworkModification` from
a branch or outage, `get_branch_susceptances_by_arc` and `to_hdf5` throw an error, and its
`ReductionContainer` holds no Ybus build configuration.
"""
function from_hdf5(
    ::Type{VirtualMODF},
    filename::AbstractString;
    linear_solver::String = _default_linear_solver(),
    max_cache_size::Int = MAX_CACHE_SIZE_MiB,
    max_base_solve_cache_bytes::Int = MAX_BASE_SOLVE_CACHE_BYTES,
)
    reader = _FromHDF5Reader(
        VirtualMODF,
        (; linear_solver, max_cache_size, max_base_solve_cache_bytes),
    )
    return open_factor_file(reader, filename)
end

function from_hdf5(
    ::Type{VirtualMODF},
    f::FactorFile;
    linear_solver::String = _default_linear_solver(),
    max_cache_size::Int = MAX_CACHE_SIZE_MiB,
    max_base_solve_cache_bytes::Int = MAX_BASE_SOLVE_CACHE_BYTES,
)
    budget = ReadBudget(f)
    core = _read_factor_core(f, budget; linear_solver = linear_solver)
    vmodf = VirtualMODF(core; max_cache_size, max_base_solve_cache_bytes)
    if haskey(f, "outages")
        _read_registered_outages!(
            f,
            get_registered_contingencies(vmodf),
            core.arc_susceptances,
            budget,
        )
    end
    return vmodf
end

"""
    from_hdf5(::Type{BranchReductionTable}, filename) -> BranchReductionTable
    from_hdf5(::Type{BranchReductionTable}, f::PMC.FactorFile) -> BranchReductionTable

Read the `branch_reduction` group that `to_hdf5(mat, filename, sys)` wrote. The function throws an
error if the file has no such group, because a file written without a `System` cannot name
its branches. It also throws an error if the format version is not 1 or a column breaks a
rule of the table.
"""
function from_hdf5(::Type{BranchReductionTable}, filename::AbstractString)
    return open_factor_file(_read_reduction_table, filename)
end

from_hdf5(::Type{BranchReductionTable}, f::FactorFile) = read_branch_reductions(f)

_read_reduction_table(f::FactorFile) = from_hdf5(BranchReductionTable, f)
