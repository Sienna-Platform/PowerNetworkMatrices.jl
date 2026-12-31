module PowerNetworkMatrices

export ABA_Matrix
export BranchArcTable
export get_branch_kind
export get_branch_id
export get_branch_parent
export get_branch_sign
export get_branch_susceptance
export get_branch_alpha
export get_branch_arc_count
export branch_flows
export LinearSolverCache
export LinearSolverType
export linear_solver_backend
export factor!
export remember_order!
export amd_order
export start_sequence!
export worker_cache
export Pivoting
export tsolve!
export condest!
export solve_w_refinement
export HalfSolves
export HalfAccumulator
export supports_half_solves
export half_solve_blocks
export half_solve_order
export left_solve!
export right_solve!
export reload!
export AutoTolerance
export discover_data_precision
export AdjacencyMatrix
export ArcAdmittanceMatrix
export BA_Matrix
export ArcModification
export ShuntModification
export ContingencySpec
export PostContingencyNetwork
export NetworkModification
export DegreeTwoReduction
export IncidenceMatrix
export LODF
export NetworkReduction
export NetworkReductionData
export PTDF
export RadialReduction
export VirtualLODF
export VirtualMODF
export VirtualPTDF
export WardReduction
export Ybus
export ZeroImpedanceBranchReduction
export apply_ybus_modification
export apply_ybus_modification!
export restore_ybus_modification!
export compute_ybus_delta
export get_applied_reductions
export get_irreducible_bus_numbers
export get_closed_switches
export DC_ABA_Matrix_Factorized
export DC_ABA_Matrix_Unfactorized
export DC_PTDF_Matrix
export DC_vPTDF_Matrix
export DC_BA_Matrix
export AC_Ybus_Matrix
export YBUS_ELTYPE
export get_sum_of_max_rating
export get_single_element_contingency_rating
export get_impedance_averaged_rating
export equivalent_branch
export arc_equivalent_branch
export branch_admittance
export get_effective_series_susceptance
export get_dc_arc_susceptance
export reduced_arc_admittance
export three_winding_arcs
export branch_flow_limits

export apply_woodbury_correction
export clear_all_caches!
export clear_caches!
export cache_statistics
export retain_modifications!
export compute_woodbury_factors
export factorize
export get_post_modification_ptdf_row
export BranchOutageTable
export BranchReductionTable
export get_outage_rows
export get_outage_ids
export get_outage_opens_arc
export get_outage_member
export from_hdf5
export get_reduction_codes
export get_retained_zero_impedance_arcs
export branch_reduction
export branch_surviving_bus
export BRANCH_REDUCTION_HAS_ARC
export BRANCH_REDUCTION_RADIAL
export BRANCH_REDUCTION_ZERO_IMPEDANCE
export BRANCH_REDUCTION_WARD
export BRANCH_REDUCTION_NOT_IN_NETWORK
export get_post_modification_ptdf_rows
export get_system_uuid
export is_factorized
export populate_cache
export to_hdf5

export find_subnetworks
export get_bus_reduction_map
export get_lodf_data
export get_network_reduction_data
export get_partial_lodf_row
export get_ptdf_data
export get_ptdf_row
export get_registered_contingencies
export get_reductions
export iterative_union_find
export validate_connectivity
export TopologySequence
export get_topology_index
export get_topology_ptdf_rows
export get_network_modification
export has_network_modification
export get_islands
export is_arc_out
export get_in_service_members
export get_in_service_entry
export get_arc_shift_injection
export has_post_contingency_network
export get_post_contingency_network
export get_post_contingency_ptdf_rows
export get_contingency_change

using DocStringExtensions
import InfrastructureSystems as IS
import PowerSystems as PSY
using PowerSystems: @u_str, PerUnit
import PowerSystems: ACBusTypes

import PowerMatricesCore as PMC
import DataStructures
import DataStructures: SortedDict
import SparseArrays
import SparseArrays: rowvals, nzrange
import LinearAlgebra
import LinearAlgebra: ldiv!, mul!, I, dot

import PowerMatricesCore:
    HDF5,
    LinearSolverCache,
    KLULinSolveCache,
    Pivoting,
    factor!,
    remember_order!,
    amd_order,
    start_sequence!,
    worker_cache,
    HalfSolves,
    HalfAccumulator,
    supports_half_solves,
    half_solve_blocks,
    half_solve_order,
    left_solve!,
    right_solve!,
    reload!,
    solve!,
    tsolve!,
    solve_sparse!,
    solve_sparse,
    condest!,
    is_factored,
    AAFactorCache,
    YBUS_ELTYPE,
    AUTO_TOLERANCE_BUS_LIMIT,
    LinearSolverType,
    KLUSolver,
    DenseSolver,
    MKLPardisoSolver,
    AppleAccelerateLUSolver,
    resolve_linear_solver,
    _has_mkl_pardiso_ext,
    _has_apple_accelerate_backend,
    linear_solver_backend,
    _default_linear_solver,
    PardisoLinSolveCache,
    with_solver,
    solve_w_refinement,
    calculate_ABA_matrix,
    _calculate_PTDF_matrix_MKLPardiso,
    AutoTolerance,
    discover_data_precision,
    DEFAULT_AUTO_TOLERANCE,
    AbsoluteCutoff,
    apply_cutoff,
    _condition_estimate,
    _dense_tol,
    RowCacheValue,
    RowCache,
    set_persistent_row!,
    pin_row!,
    _cached_row,
    ArcModification,
    ShuntModification,
    NetworkModification,
    ContingencySpec,
    WoodburyFactors,
    _merge_arc_modifications,
    get_representative,
    union_sets!,
    _build_bus_to_valid_idx,
    sparsify,
    _create_factorization,
    _solve_factorization,
    _ba_column_susceptance,
    _extract_arc_susceptances,
    _get_PTDF_A_diag,
    make_ax_ref,
    _arc_susceptance_sign,
    _gather_to_buses!,
    get_axes,
    get_lookup,
    get_arc_lookup,
    get_bus_lookup,
    get_arc_axis,
    get_bus_axis,
    get_ref_bus,
    get_system_uuid,
    get_cutoff,
    get_tol,
    get_tol_spec,
    get_network_data,
    _get_BA,
    _get_arc_susceptances,
    _get_valid_ix,
    _publish_once!,
    get_PTDF_A_diag,
    MAX_ARC_SUSCEPTANCE,
    _singular_column_text,
    ptdf_row!,
    ptdf_row,
    apply_dist_slack!,
    _check_dist_slack_network,
    _check_same_length,
    _check_unique,
    ReadBudget,
    _check_stored_type,
    MAX_FIXED_STRING_BYTES,
    _charge!,
    _check_before_read,
    _read,
    _write_strings!,
    _write_string_attribute!,
    _write_system_uuid!,
    _group,
    write_factor_core,
    read_factor_arrays,
    read_dist_slack,
    _read_branch_names,
    BranchArcTable,
    get_branch_kind,
    get_branch_id,
    get_branch_parent,
    get_branch_sign,
    get_branch_susceptance,
    get_branch_alpha,
    get_branch_arc_count,
    branch_flows,
    read_branch_map,
    _check_branch_map,
    _write_branch_map!,
    Winding,
    PRIMARY,
    SECONDARY,
    TERTIARY,
    BranchReductionTable,
    branch_reduction,
    branch_surviving_bus,
    BRANCH_REDUCTION_HAS_ARC,
    BRANCH_REDUCTION_RADIAL,
    BRANCH_REDUCTION_ZERO_IMPEDANCE,
    BRANCH_REDUCTION_WARD,
    BRANCH_REDUCTION_NOT_IN_NETWORK,
    read_branch_reductions,
    _write_branch_reduction!,
    BranchOutageTable,
    get_outage_rows,
    get_outage_ids,
    get_outage_opens_arc,
    get_outage_member,
    read_branch_outages,
    _read_registered_outages!,
    write_branch_outages!,
    write_registered_outages!,
    FactorFile,
    open_factor_file,
    write_branch_names!,
    write_reduction_records!,
    read_reduction_records,
    _write_factor_file_atomically,
    _ReductionRecords,
    REDUCTION_CODE_ZERO_IMPEDANCE,
    REDUCTION_CODE_RADIAL,
    REDUCTION_CODE_DEGREE_TWO,
    REDUCTION_CODE_WARD,
    get_core,
    BridgeTree,
    is_bridge,
    bridge_far_side,
    find_bridges,
    BridgeLabels,
    _woodbury_factors_from_Z,
    _changed_modifications,
    WoodburyBasis,
    _base_network_factors,
    _basis_columns,
    _post_contingency_bus_labels,
    _island_labels,
    _woodbury_rank,
    _arcs_fully_opened,
    _arc_modification_vector,
    _post_modification_susceptance,
    _BASE_NETWORK,
    _RowPlan,
    _base_topology_row_plan,
    _rows_from_plans,
    _evaluate_row_plans,
    _woodbury_correction!,
    _compute_woodbury_factors,
    _apply_woodbury_correction,
    apply_woodbury_correction,
    compute_woodbury_factors,
    worker_core,
    worker_network_data,
    _check_worker_core,
    solve_bus_angles!,
    arc_flows!,
    WoodburyFlowScratch,
    PostContingencyNetwork,
    _on_base_topology,
    ContingencyStageCache,
    get_contingency_factor_cache,
    get_contingency_change,
    get_network_row_caches,
    get_max_base_solve_cache_bytes,
    _factors_from_base!,
    _modification_row_plan,
    _EMPTY_ROW_CACHE,
    _network_row_cache,
    _post_contingency_ptdf_rows!,
    _empty_network_entries!,
    cache_statistics,
    clear_caches!

const KLUWrapper = PMC.KLUWrapper
const AccelerateWrapper = PMC.AccelerateWrapper

@template DEFAULT = """
                    $(SIGNATURES)
                    $(DOCSTRING)
                    """

# network calculations
include("PowerNetworkMatrix.jl")
include("ThreeWindingTransformerCircuit.jl")
include("definitions.jl")
include("EquivalentBranch.jl")
include("BranchesSeries.jl")
include("BranchesParallel.jl")
include("NetworkReduction.jl")
include("radial_reduction.jl")
include("degree_two_reduction.jl")
include("ward_reduction.jl")
# ZIBR's spec marker must precede ReductionContainer (which dispatches
# `validate_reduction_type` on it). Its `get_reduction(::Ybus, ...)` lives in
# `apply_zero_impedance_reduction.jl`, included after `Ybus.jl` below.
include("zero_impedance_branch_reduction.jl")
include("ReductionContainer.jl")
include("NetworkReductionData.jl")
include("BranchCatalog.jl")
include("ArcAdmittanceMatrix.jl")
include("YbusACBranches.jl")
include("Ybus.jl")
include("apply_zero_impedance_reduction.jl")
include("IncidenceMatrix.jl")
include("reduction_helpers.jl")
include("irreducible_bus_selection.jl")
include("AdjacencyMatrix.jl")
include("connectivity_checks.jl")
include("subnetworks.jl")
include("common.jl")
include("BranchAdmittance.jl")
include("BA_ABA_matrices.jl")
include("virtual_factor_helpers.jl")
include("virtual_factor_core.jl")
include("ptdf_calculations.jl")
include("virtual_ptdf_calculations.jl")
include("PowerflowMatrixTypes.jl")
include("lodf_calculations.jl")
include("virtual_lodf_calculations.jl")
include("network_modification.jl")
include("virtual_ptdf_modification.jl")
include("modf_reduction_consistency.jl")
include("virtual_modf_calculations.jl")
include("woodbury_kernel.jl")
include("populate_cache.jl")
include("virtual_workers.jl")
include("topology_sequence.jl")
include("system_utils.jl")
include("serialization.jl")
include("factor_file_io.jl")

"""
    to_hdf5(mat, filename_or_group[, sys]; kwargs...)

Write the factor data of a `VirtualPTDF` or `VirtualMODF` to a factor file, an HDF5 file, or
into an empty group of an open HDF5 file.
"""
function to_hdf5 end

"""
    from_hdf5(T, filename_or_group; kwargs...)

Read a matrix or a table from a factor file, or from a group of an open HDF5 file that
`to_hdf5` wrote.
"""
function from_hdf5 end

end
