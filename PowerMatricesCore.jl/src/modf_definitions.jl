"""
    ArcModification

A susceptance change on a single aggregated arc, with the matching change in the arc's DC
phase-shift injection and optional Ybus Pi-model deltas.
Full outage: `delta_b = -b_arc`. Single circuit on double-circuit: `delta_b = -b_circuit`.

# Fields
- `arc_index::Int`: Index of the modified arc in the network matrix.
- `delta_b::Float64`: Change in susceptance (negative for an outage or reduction).
- `delta_shift_injection::Float64`: Change in the arc's DC shift injection `b·α`, oriented
  to the arc, system base. Zero for every unshifted circuit.
- `delta_y11::ComplexF32`: Change in Pi-model self-admittance at the from bus.
- `delta_y12::ComplexF32`: Change in Pi-model mutual admittance (from -> to).
- `delta_y21::ComplexF32`: Change in Pi-model mutual admittance (to -> from).
- `delta_y22::ComplexF32`: Change in Pi-model self-admittance at the to bus.
- `opened::Int`: Number of the arc's members taken out of service: one per tripped branch,
  every member for a full arc outage, zero for a partial change. A `Ybus` modified in place
  treats an arc whose members are all out as removed.
"""
struct ArcModification
    arc_index::Int
    delta_b::Float64
    delta_shift_injection::Float64
    delta_y11::ComplexF32
    delta_y12::ComplexF32
    delta_y21::ComplexF32
    delta_y22::ComplexF32
    opened::Int
end

"""
Convenience constructor for an unshifted arc with no Pi-model deltas and no members opened.
It changes only the DC susceptance. `apply_ybus_modification!` leaves the Ybus
admittances unchanged for it and never removes the arc, even when `delta_b = -b_arc`.
"""
function ArcModification(arc_index::Int, delta_b::Float64)
    z = zero(YBUS_ELTYPE)
    return ArcModification(arc_index, delta_b, 0.0, z, z, z, z, 0)
end

"""
    ShuntModification

A diagonal admittance change on a single bus (shunt outage or modification).
Used to track shunt component outages
that affect the Ybus but not DC sensitivity factors.

# Fields
- `bus_index::Int`: Index of the bus in the network matrix.
- `delta_y::ComplexF32`: Change in shunt admittance (negative for an outage).
"""
struct ShuntModification
    bus_index::Int
    delta_y::ComplexF32
end

"""
Merge ArcModifications that target the same arc index.
"""
function _merge_arc_modifications(mods::Vector{ArcModification})
    length(mods) <= 1 && return mods
    by_arc = Dict{
        Int,
        Tuple{Float64, Float64, ComplexF64, ComplexF64, ComplexF64, ComplexF64, Int},
    }()
    for m in mods
        prev = get(
            by_arc,
            m.arc_index,
            (
                0.0,
                0.0,
                zero(ComplexF64),
                zero(ComplexF64),
                zero(ComplexF64),
                zero(ComplexF64),
                0,
            ),
        )
        by_arc[m.arc_index] = (
            prev[1] + m.delta_b,
            prev[2] + m.delta_shift_injection,
            prev[3] + m.delta_y11,
            prev[4] + m.delta_y12,
            prev[5] + m.delta_y21,
            prev[6] + m.delta_y22,
            prev[7] + m.opened,
        )
    end
    return [
        ArcModification(
            idx,
            vals[1],
            vals[2],
            YBUS_ELTYPE(vals[3]),
            YBUS_ELTYPE(vals[4]),
            YBUS_ELTYPE(vals[5]),
            YBUS_ELTYPE(vals[6]),
            vals[7],
        ) for (idx, vals) in sort!(collect(by_arc); by = first)
    ]
end

"""
Merge ShuntModifications that target the same bus index, sorted by bus index.
"""
function _merge_shunt_modifications(mods::Vector{ShuntModification})
    length(mods) <= 1 && return mods
    # Accumulate in ComplexF64 to avoid precision loss, downcast on output.
    by_bus = Dict{Int, ComplexF64}()
    for m in mods
        by_bus[m.bus_index] = get(by_bus, m.bus_index, zero(ComplexF64)) + m.delta_y
    end
    # Sort by bus index so that hash/== are insertion-order independent,
    # preventing cache misses when identical modifications arrive in different order.
    return [
        ShuntModification(idx, YBUS_ELTYPE(dy)) for
        (idx, dy) in sort!(collect(by_bus); by = first)
    ]
end

"""
    NetworkModification

Canonical description of topology changes to a power network.
Wraps arc susceptance changes, shunt admittance changes, and islanding status.
No dependency on the system data after construction.

# Fields
- `label::String`: Human-readable identifier for the modification.
- `arc_modifications::Tuple{Vararg{ArcModification}}`: One entry per affected arc (immutable).
- `shunt_modifications::Tuple{Vararg{ShuntModification}}`: One entry per affected shunt bus (immutable).
- `is_islanding::Bool`: Whether a fully outaged three-winding transformer isolates a real
  terminal bus. It is `false` for every other modification, including one that opens arcs and
  cuts buses off the network. To test whether an outage splits the network, use
  `PowerMatricesCore.is_islanding` on its contingency, which reads the Woodbury factors.

Modification vectors are converted to tuples at construction time to guarantee
immutability. This is required because `NetworkModification` is used as a `Dict`
key (via custom `hash`/`==`) in VirtualMODF caches; mutable fields would
silently corrupt lookups if modified after insertion.
"""
struct NetworkModification
    label::String
    arc_modifications::Tuple{Vararg{ArcModification}}
    shunt_modifications::Tuple{Vararg{ShuntModification}}
    is_islanding::Bool
    function NetworkModification(
        label::String,
        mods::Vector{ArcModification},
        shunt_mods::Vector{ShuntModification},
        is_islanding::Bool,
    )
        return new(
            label,
            Tuple(_merge_arc_modifications(mods)),
            Tuple(_merge_shunt_modifications(shunt_mods)),
            is_islanding,
        )
    end
    function NetworkModification(
        label::String,
        mods::Vector{ArcModification},
    )
        return new(label, Tuple(_merge_arc_modifications(mods)), (), false)
    end
end

# `label` is intentionally excluded from hash and equality so that physically
# identical modifications compare equal regardless of naming. The woodbury_cache
# in VirtualMODF relies on this property for cache hits across naming paths.
Base.hash(m::NetworkModification, h::UInt) =
    hash((m.arc_modifications, m.shunt_modifications, m.is_islanding), h)

Base.:(==)(a::NetworkModification, b::NetworkModification) =
    a.arc_modifications == b.arc_modifications &&
    a.shunt_modifications == b.shunt_modifications &&
    a.is_islanding == b.is_islanding

# The empty modification: VirtualMODF caches base-network rows under this key.
const _BASE_NETWORK = NetworkModification("base", ArcModification[])

# The Woodbury kernel takes a `Vector`: a tuple of unknown length makes its calls dynamic.
_arc_modification_vector(mod::NetworkModification) =
    collect(ArcModification, mod.arc_modifications)
_shunt_modification_vector(mod::NetworkModification) =
    collect(ShuntModification, mod.shunt_modifications)

"""
    ContingencySpec

A resolved, self-contained contingency specification backed by a
[`NetworkModification`](@ref). The id links back to the source
outage for caching purposes.

# Fields
- `id::Int`: The integer id of the source outage.
- `modification::NetworkModification`: The network topology change.
"""
struct ContingencySpec
    id::Int
    modification::NetworkModification
end

"""
$(TYPEDSIGNATURES)

Construct a `NetworkModification` from an existing [`ContingencySpec`](@ref).
"""
function NetworkModification(ctg::ContingencySpec)
    return ctg.modification
end

"""
    WoodburyBasis

Low-rank form `B_post = B̃ + U D Uᵀ` of a network change. Column `j` of `U` is
`scale[j] * (e_{p[j]} − e_{q[j]})` in bus positions.

In node-pair form the update is on the buses live after the change, where `B̃` is the Schur
complement of the starting network's Laplacian on its live buses onto the buses live after the
change (`B_start` itself when the change kills no bus). The Schur complement is defined only
when the dead block is nonsingular; otherwise the basis falls back to arc form. The arc-form
basis represents the original update in full-bus coordinates, and its columns can touch dead
buses, so `B̃` carries no Schur-complement meaning there.

In arc form every column is one changed arc `e`, in the change's order: `(p, q)` are the
arc's from and to positions, `scale = arc_susceptance_signs[e]` and `D` is the diagonal of
signed susceptance changes. Otherwise the columns are node differences `e_{t_j} − e_{t_1}` over
the live terminals of each connected component of the changed subgraph, and `D` is block
diagonal with the negated Kron reduction of each component.
"""
struct WoodburyBasis
    p::Vector{Int}
    q::Vector{Int}
    scale::Vector{Float64}
    D::Matrix{Float64}
    arc_form::Bool
end

Base.length(b::WoodburyBasis) = length(b.p)

"""
    WoodburyFactors

Cached Woodbury intermediates shared across monitored arcs for one contingency.
Computed from van Dijk et al. Eq. 29:
    B_m⁻¹ = B_r⁻¹ - B_r⁻¹ U (A⁻¹ + U⊤ B_r⁻¹ U)⁻¹ U⊤ B_r⁻¹

The columns of `U` are those of `basis`; their number `r` is the rank of the update.

# Fields
- `Z::Matrix{Float64}`: B⁻¹U matrix (n_bus × r), one column per column of `basis`
- `W_inv::Matrix{Float64}`: Pre-inverted W = (D⁻¹ + U⊤B⁻¹U)⁻¹ (r × r). In arc form, a closed
  form gives it for r ≤ 2 and the LU of `S = diag(signed Δb)·W` otherwise; in node-pair form,
  `S⁻¹D` with `S = I + D U⊤B⁻¹U` factorized by LU. For an island in arc form, it is a
  pseudo-inverse.
- `arc_indices::Vector{Int}`: Arc indices of the changed arcs. A changed arc is a modified arc
  with a nonzero `delta_b`.
- `delta_b::Vector{Float64}`: Susceptance change per changed arc
- `arc_out::Vector{Bool}`: Per changed arc, whether the modification opens every member of
  the arc. Set from member counts, because the summed `delta_b` of a lossy parallel group
  does not cancel the arc susceptance exactly.
- `is_islanding::Bool`: Whether the modified network has buses outside the islands holding a
  reference bus
- `bus_island_labels::Vector{Int}`: Post-contingency connected-component label per
  bus position, used to force entries of buses disconnected from the monitored arc
  to exactly zero. Empty unless `is_islanding`.
- `reference_labels::Vector{Int}`: The labels in `bus_island_labels` of the islands holding a
  reference bus. Empty unless `is_islanding`.
- `basis::WoodburyBasis`: The columns of `U` and the matrix `D`
"""
struct WoodburyFactors
    Z::Matrix{Float64}
    W_inv::Matrix{Float64}
    arc_indices::Vector{Int}
    delta_b::Vector{Float64}
    arc_out::Vector{Bool}
    is_islanding::Bool
    bus_island_labels::Vector{Int}
    reference_labels::Vector{Int}
    basis::WoodburyBasis
end
