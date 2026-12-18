"""
    WardReduction <: NetworkReduction

A [`NetworkReduction`](@ref) that eliminates external buses while preserving the
electrical behavior within the study area, using Ward equivalencing. External buses
are mapped to boundary buses based on impedance criteria, and equivalent admittances
are computed.

# Fields
- `study_buses::Vector{Int}`: bus numbers to retain in the reduced network. They must
  include every bus that `Ybus(sys; irreducible_components, closed_switches)` keeps (see
  `get_reduction_exempt_buses`), or the bus it merged into when the zero-impedance
  reduction merged it; the reduction throws otherwise.

# Examples
```julia
# Create ward reduction with internal bus numbers 101, 102, and 103
reduction = WardReduction([101, 102, 103])

# Apply to system
ybus = Ybus(system; network_reductions=[reduction])
```
"""
struct WardReduction <: NetworkReduction
    study_buses::Vector{Int}
end
get_study_buses(nr::WardReduction) = nr.study_buses

"""
    get_ward_reduction(data, bus_lookup, arc_axis, boundary_buses, ref_bus_numbers, study_buses, subnetwork_bus_axis)

Perform Ward reduction to create an equivalent network representation.

Ward reduction is a network reduction technique that eliminates external buses while preserving 
the electrical characteristics seen from the study buses. External buses are mapped to boundary 
buses based on impedance criteria, and equivalent admittances are computed.

# Arguments
- `data::SparseArrays.SparseMatrixCSC{YBUS_ELTYPE, Int}`: Admittance matrix of the system
- `bus_lookup::Dict{Int, Int}`: Dictionary mapping bus numbers to matrix indices
- `arc_axis::Vector{Tuple{Int, Int}}`: Vector of all arc tuples in the system
- `boundary_buses::Set{Int}`: Set of boundary bus numbers between study and external areas
- `ref_bus_numbers::Set{Int}`: Set of reference bus numbers
- `study_buses::Vector{Int}`: Vector of study bus numbers to retain
- `subnetwork_bus_axis::Vector{Int}`: Bus numbers in the selected subnetwork to reduce

# Returns
- `Tuple`: Contains bus reduction map, reverse bus search map, added branch map, and added admittance map
"""
function get_ward_reduction(
    data::SparseArrays.SparseMatrixCSC{YBUS_ELTYPE, Int},
    bus_lookup::Dict{Int, Int},
    arc_axis::Vector{Tuple{Int, Int}},
    boundary_buses::Set{Int},
    ref_bus_numbers::Set{Int},
    study_buses::Vector{Int},
    subnetwork_bus_axis::Vector{Int},
)
    # Restrict Ward operations to the study subnetwork.
    all_buses = subnetwork_bus_axis
    subnetwork_bus_indices = [bus_lookup[x] for x in all_buses]
    subnetwork_bus_lookup = Dict(bus => ix for (ix, bus) in enumerate(all_buses))
    # Promote to ComplexF64 for the KLU factorizations below; libklu only
    # exposes `klu_l_*` (double) and `klu_zl_*` (complex double) entry points.
    subnetwork_data = SparseArrays.SparseMatrixCSC{ComplexF64, Int}(
        data[subnetwork_bus_indices, subnetwork_bus_indices],
    )
    boundary_buses = collect(intersect(boundary_buses, Set(all_buses)))

    boundary_bus_indices = [subnetwork_bus_lookup[x] for x in boundary_buses]
    external_buses = setdiff(all_buses, study_buses)
    n_buses = length(all_buses)

    bus_reduction_map_index = Dict{Int, Set{Int}}(k => Set{Int}() for k in study_buses)

    added_arc_impedance_map = Dict{Tuple{Int, Int}, PSY.GenericArcImpedance}()
    added_admittance_map = Dict{Int, PSY.FixedAdmittance}()
    if isempty(boundary_buses)
        first_ref_study_bus = findfirst(x -> x ∈ ref_bus_numbers, study_buses)
        @error "no boundary buses found; cannot make bus_reduction_map based on impedance based criteria. mapping all external buses to the first reference bus ($first_ref_study_bus)"
        bus_reduction_map_index[first_ref_study_bus] = Set(external_buses)
    else
        K = klu_factorize(subnetwork_data)
        n_boundary = length(boundary_buses)
        E = SparseArrays.sparse(
            boundary_bus_indices,
            collect(1:n_boundary),
            ones(ComplexF64, n_boundary),
            n_buses, n_boundary,
        )
        Z_boundary_cols = Matrix{ComplexF64}(undef, n_buses, n_boundary)
        solve_sparse!(K, E, Z_boundary_cols)

        for b in external_buses
            row_index = subnetwork_bus_lookup[b]
            # The electrical distance to boundary bus j is Z[b,b] + Z[j,j] - 2 Z[b,j].
            # Z[b,b] is the same for every j, so it is dropped from the comparison.
            closest_j = argmin(
                imag(Z_boundary_cols[boundary_bus_indices[k], k]) -
                2 * imag(Z_boundary_cols[row_index, k]) for k in 1:n_boundary
            )
            push!(bus_reduction_map_index[boundary_buses[closest_j]], b)
        end
    end
    reverse_bus_search_map =
        _make_reverse_bus_search_map(bus_reduction_map_index, length(all_buses))

    #Populate matrices for computing external equivalent
    external_bus_indices = [subnetwork_bus_lookup[x] for x in external_buses]
    y_ee = subnetwork_data[external_bus_indices, external_bus_indices]
    y_be = subnetwork_data[
        boundary_bus_indices,
        external_bus_indices,
    ]
    y_eb = subnetwork_data[
        external_bus_indices,
        boundary_bus_indices,
    ]

    # Eq. (2.16) from https://core.ac.uk/download/pdf/79564835.pdf.
    y_ee_cache = klu_factorize(y_ee)
    y_eq = y_be * solve_sparse(y_ee_cache, y_eb)
    _check_ward_equivalent_symmetry(y_eq, boundary_buses)
    #Loop upper diagonal of Yeq
    for ix in 1:length(boundary_buses)
        for jx in ix:length(boundary_buses)
            bus_ix = boundary_buses[ix]
            bus_jx = boundary_buses[jx]
            if y_eq[ix, jx] != 0.0
                if ix != jx
                    arc_impedance = 1.0 / y_eq[ix, jx]
                    generic_arc_impedance = PSY.GenericArcImpedance(;
                        name = "",
                        available = true,
                        active_power_flow = 0.0,
                        reactive_power_flow = 0.0,
                        operational_flow_limit = (
                            from_to = (min = -1e6, max = 1e6),
                            to_from = (min = -1e6, max = 1e6),
                        ),
                        arc = PSY.Arc(nothing),
                        r = real(arc_impedance),
                        x = imag(arc_impedance),
                        input_basis = u"CU",
                    )
                    Y11, Y12, _, Y22 = ybus_branch_entries(generic_arc_impedance)
                    @assert isapprox(-1.0 * Y12, y_eq[ix, jx])
                    #check if the arc of virtual line is already existing so we don't add an additional arc
                    if (bus_ix, bus_jx) ∈ arc_axis
                        arc_key = (bus_ix, bus_jx)
                        y_eq[ix, ix] -= Y11
                        y_eq[jx, jx] -= Y22
                    else
                        arc_key = (bus_jx, bus_ix)
                        y_eq[ix, ix] -= Y22
                        y_eq[jx, jx] -= Y11
                    end
                    added_arc_impedance_map[arc_key] = generic_arc_impedance
                end
            end
        end
    end
    for ix in 1:length(boundary_buses)
        bus_ix = boundary_buses[ix]
        if y_eq[ix, ix] != 0.0
            added_admittance_map[bus_ix] = PSY.FixedAdmittance(;
                name = "",
                available = true,
                bus = PSY.ACBus(nothing),
                Y = y_eq[ix, ix],
            )
        end
    end
    return bus_reduction_map_index,
    reverse_bus_search_map,
    added_arc_impedance_map,
    added_admittance_map
end

const WARD_SYMMETRY_RTOL = 1e-8

# GenericArcImpedance is symmetric and the equivalent is built from the upper triangle only, so
# an asymmetric y_eq (phase shifters in the external area) would be dropped silently.
function _check_ward_equivalent_symmetry(y_eq::AbstractMatrix, boundary_buses::Vector{Int})
    scale = maximum(abs, y_eq; init = 0.0)
    n = length(boundary_buses)
    for ix in 1:n, jx in (ix + 1):n
        asymmetry = abs(y_eq[ix, jx] - y_eq[jx, ix])
        if asymmetry > WARD_SYMMETRY_RTOL * scale
            throw(
                IS.DataFormatError(
                    "Ward equivalent is asymmetric between boundary buses " *
                    "$(boundary_buses[ix]) and $(boundary_buses[jx]): " *
                    "|y_eq[i,j] - y_eq[j,i]| = $(asymmetry) (scale $(scale)). " *
                    "A phase-shifting transformer in the external area cannot be " *
                    "represented by a symmetric GenericArcImpedance equivalent.",
                ),
            )
        end
    end
    return
end
