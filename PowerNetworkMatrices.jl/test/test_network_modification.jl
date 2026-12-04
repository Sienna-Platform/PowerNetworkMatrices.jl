@testset "NetworkModification: single-line outage matches rebuilt PTDF" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys5")
    vptdf = VirtualPTDF(sys)

    arc_ax = PNM.get_arc_axis(vptdf)
    bus_ax = PNM.get_bus_axis(vptdf)
    n_arcs = length(arc_ax)
    n_buses = length(bus_ax)
    arc_lookup = PNM.get_arc_lookup(vptdf)

    for e in 1:n_arcs
        outaged_arc = arc_ax[e]

        # Woodbury-corrected PTDF rows via the new API
        mod = NetworkModification(vptdf, outaged_arc)
        wf = compute_woodbury_factors(vptdf, mod)

        # The outaged arc row should be all zeros (b_mon_post = 0)
        outaged_row = apply_woodbury_correction(vptdf, e, wf)
        @test all(abs.(outaged_row) .< 1e-10)

        # Rebuild PTDF from a fresh system with the line disabled
        sys_mod = PSB.build_system(PSB.PSITestSystems, "c_sys5")
        lines = collect(PSY.get_components(PSY.ACBranch, sys_mod))
        outaged_line = nothing
        for l in lines
            arc = PSY.get_arc(l)
            arc_tuple = (arc.from.number, arc.to.number)
            if arc_tuple == outaged_arc
                outaged_line = l
                break
            end
        end
        @test !isnothing(outaged_line)
        PSY.set_available!(outaged_line, false)
        ptdf_rebuilt = PTDF(sys_mod)
        rebuilt_arc_ax = PNM.get_arc_axis(ptdf_rebuilt)
        rebuilt_arc_lookup = PNM.get_arc_lookup(ptdf_rebuilt)
        rebuilt_bus_lookup = PNM.get_bus_lookup(ptdf_rebuilt)

        # Compare each surviving arc's PTDF row
        for m in 1:n_arcs
            m == e && continue  # skip outaged arc
            monitored_arc = arc_ax[m]

            # Woodbury-corrected row
            wb_row = apply_woodbury_correction(vptdf, m, wf)

            # Find matching row in rebuilt PTDF
            if !haskey(rebuilt_arc_lookup, monitored_arc)
                continue
            end
            rebuilt_m = rebuilt_arc_lookup[monitored_arc]

            # Compare bus-by-bus using bus number matching
            for (b_idx, bus_num) in enumerate(bus_ax)
                if haskey(rebuilt_bus_lookup, bus_num)
                    rb_idx = rebuilt_bus_lookup[bus_num]
                    @test isapprox(
                        wb_row[b_idx],
                        ptdf_rebuilt[rebuilt_m, rb_idx],
                        atol = 1e-6,
                    )
                end
            end
        end
    end
end

@testset "NetworkModification: multi-line outage matches rebuilt PTDF" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys5")
    vptdf = VirtualPTDF(sys)

    arc_ax = PNM.get_arc_axis(vptdf)
    bus_ax = PNM.get_bus_axis(vptdf)
    n_arcs = length(arc_ax)
    arc_lookup = PNM.get_arc_lookup(vptdf)
    arc_sus = vptdf.arc_susceptances

    # Outage arcs 1 and 2 simultaneously
    e1, e2 = 1, 2
    mods = [
        ArcModification(e1, -arc_sus[e1]),
        ArcModification(e2, -arc_sus[e2]),
    ]
    mod = NetworkModification("multi_outage", mods)
    wf = compute_woodbury_factors(vptdf, mod)

    # Rebuild PTDF with both lines disabled
    sys_mod = PSB.build_system(PSB.PSITestSystems, "c_sys5")
    outaged_arcs = Set([arc_ax[e1], arc_ax[e2]])
    for l in PSY.get_components(PSY.ACBranch, sys_mod)
        arc = PSY.get_arc(l)
        arc_tuple = (arc.from.number, arc.to.number)
        if arc_tuple ∈ outaged_arcs
            PSY.set_available!(l, false)
        end
    end
    ptdf_rebuilt = PTDF(sys_mod)
    rebuilt_arc_lookup = PNM.get_arc_lookup(ptdf_rebuilt)
    rebuilt_bus_lookup = PNM.get_bus_lookup(ptdf_rebuilt)

    # Compare surviving arcs
    for m in 1:n_arcs
        m ∈ (e1, e2) && continue
        monitored_arc = arc_ax[m]

        wb_row = apply_woodbury_correction(vptdf, m, wf)

        if !haskey(rebuilt_arc_lookup, monitored_arc)
            continue
        end
        rebuilt_m = rebuilt_arc_lookup[monitored_arc]

        for (b_idx, bus_num) in enumerate(bus_ax)
            if haskey(rebuilt_bus_lookup, bus_num)
                rb_idx = rebuilt_bus_lookup[bus_num]
                @test isapprox(
                    wb_row[b_idx],
                    ptdf_rebuilt[rebuilt_m, rb_idx],
                    atol = 1e-6,
                )
            end
        end
    end

    # Outaged arcs should be zeros
    for e in (e1, e2)
        outaged_row = apply_woodbury_correction(vptdf, e, wf)
        @test all(abs.(outaged_row) .< 1e-10)
    end
end

@testset "NetworkModification: one-shot API and getindex consistency" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys5")
    vptdf = VirtualPTDF(sys)

    arc_ax = PNM.get_arc_axis(vptdf)
    arc_tuple = arc_ax[1]

    mod = NetworkModification(vptdf, arc_tuple)

    # Two-step API
    wf = compute_woodbury_factors(vptdf, mod)
    row_twostep = apply_woodbury_correction(vptdf, 2, wf)

    # One-shot API
    row_oneshot = get_post_modification_ptdf_row(vptdf, 2, mod)

    # getindex API
    row_getindex = vptdf[2, mod]

    # Tuple-indexed getindex
    row_tuple = vptdf[arc_ax[2], mod]

    @test isapprox(row_twostep, row_oneshot, atol = 1e-14)
    @test isapprox(row_twostep, row_getindex, atol = 1e-14)
    @test isapprox(row_twostep, row_tuple, atol = 1e-14)
end

@testset "NetworkModification: matches VirtualMODF for N-1" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys5")
    vptdf = VirtualPTDF(sys)
    vmodf = VirtualMODF(sys)

    n_arcs = length(PNM.get_arc_axis(vptdf))

    for e in 1:n_arcs
        b_e = vptdf.arc_susceptances[e]
        ctg_id = e + 10000
        ctg = ContingencySpec(
            ctg_id,
            NetworkModification("test_$e", [ArcModification(e, -b_e)]),
        )
        vmodf.contingency_cache[ctg_id] = ctg

        mod = NetworkModification(ctg)
        wf = compute_woodbury_factors(vptdf, mod)

        for m in 1:n_arcs
            modf_row = PNM._compute_modf_entry(vmodf, m, ctg.modification)
            wb_row = apply_woodbury_correction(vptdf, m, wf)
            @test isapprox(wb_row, modf_row, atol = 1e-10)
        end
        empty!(vmodf.woodbury_cache)
    end
end

@testset "NetworkModification: from branch component" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys5")
    vptdf = VirtualPTDF(sys)

    line = first(PSY.get_components(PSY.Line, sys))
    mod = NetworkModification(vptdf, line)

    @test !isempty(mod.arc_modifications)
    @test mod.label == PSY.get_name(line)

    # Should produce a valid row
    row = get_post_modification_ptdf_row(vptdf, 1, mod)
    @test length(row) == length(PNM.get_bus_axis(vptdf))
end

@testset "NetworkModification: 14-bus system single-line outage" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14")
    vptdf = VirtualPTDF(sys)

    arc_ax = PNM.get_arc_axis(vptdf)
    bus_ax = PNM.get_bus_axis(vptdf)
    arc_lookup = PNM.get_arc_lookup(vptdf)

    # Outage first arc
    outaged_arc = arc_ax[1]
    mod = NetworkModification(vptdf, outaged_arc)
    wf = compute_woodbury_factors(vptdf, mod)

    # Rebuild with line disabled
    sys_mod = PSB.build_system(PSB.PSITestSystems, "c_sys14")
    for l in PSY.get_components(PSY.ACBranch, sys_mod)
        arc = PSY.get_arc(l)
        if (arc.from.number, arc.to.number) == outaged_arc
            PSY.set_available!(l, false)
            break
        end
    end
    ptdf_rebuilt = PTDF(sys_mod)
    rebuilt_arc_lookup = PNM.get_arc_lookup(ptdf_rebuilt)
    rebuilt_bus_lookup = PNM.get_bus_lookup(ptdf_rebuilt)

    # Compare surviving arcs
    n_arcs = length(arc_ax)
    for m in 2:n_arcs
        monitored_arc = arc_ax[m]
        wb_row = apply_woodbury_correction(vptdf, m, wf)

        if !haskey(rebuilt_arc_lookup, monitored_arc)
            continue
        end
        rebuilt_m = rebuilt_arc_lookup[monitored_arc]

        for (b_idx, bus_num) in enumerate(bus_ax)
            if haskey(rebuilt_bus_lookup, bus_num)
                rb_idx = rebuilt_bus_lookup[bus_num]
                @test isapprox(
                    wb_row[b_idx],
                    ptdf_rebuilt[rebuilt_m, rb_idx],
                    atol = 1e-6,
                )
            end
        end
    end
end

@testset "NetworkModification: full ThreeWindingTransformer outage" begin
    sys = PSB.build_system(PSB.PSITestSystems, "case10_radial_series_reductions")
    trf = first(PSY.get_components(PSY.ThreeWindingTransformer, sys))
    vptdf = VirtualPTDF(sys)

    # Full 3WT outage should produce 3 arc modifications (one per winding)
    mod = NetworkModification(vptdf, trf)
    @test length(mod.arc_modifications) == 3
    @test mod.label == PSY.get_name(trf)

    # Each modification should have negative delta_b (removing susceptance)
    for am in mod.arc_modifications
        @test am.delta_b < 0
    end

    # Should produce valid PTDF rows
    row = get_post_modification_ptdf_row(vptdf, 1, mod)
    @test length(row) == length(PNM.get_bus_axis(vptdf))
end

@testset "NetworkModification: single ThreeWindingTransformerCircuit outage" begin
    sys = PSB.build_system(PSB.PSITestSystems, "case10_radial_series_reductions")
    trf = first(PSY.get_components(PSY.ThreeWindingTransformer, sys))
    vptdf = VirtualPTDF(sys)
    nr = PNM.get_network_reduction_data(vptdf)
    arc_lookup = PNM.get_arc_lookup(vptdf)

    # Single winding outage: exactly one arc modification, targeting THIS winding's arc
    # (siblings and the star point are untouched), with a Ybus delta equal to the negated
    # Pi-model of just that winding.
    winding_arc_indices =
        Dict(
            w => arc_lookup[PNM.get_arc_tuple(
                PNM.ThreeWindingTransformerCircuit(trf, w),
                nr,
            )] for w in 1:3
        )
    for w in 1:3
        winding = PNM.ThreeWindingTransformerCircuit(trf, w)
        mod = NetworkModification(vptdf, winding)
        @test length(mod.arc_modifications) == 1
        am = mod.arc_modifications[1]
        @test am.delta_b < 0
        @test am.arc_index == winding_arc_indices[w]
        sibling_indices = [winding_arc_indices[s] for s in 1:3 if s != w]
        @test am.arc_index ∉ sibling_indices
        Y11, Y12, Y21, Y22 = PNM.ybus_branch_entries(winding, nr)
        @test am.delta_y11 ≈ ComplexF32(-Y11)
        @test am.delta_y12 ≈ ComplexF32(-Y12)
        @test am.delta_y21 ≈ ComplexF32(-Y21)
        @test am.delta_y22 ≈ ComplexF32(-Y22)
    end
end

@testset "NetworkModification: partial ThreeWindingTransformer (disabled winding)" begin
    sys = PSB.build_system(PSB.PSITestSystems, "case10_radial_series_reductions")
    trf = first(PSY.get_components(PSY.ThreeWindingTransformer, sys))

    # Disable one winding before building the matrix
    PSY.set_available!(PSY.get_secondary_circuit(trf), false)
    vptdf = VirtualPTDF(sys)

    # Full 3WT outage should only produce 2 mods (secondary is unavailable)
    mod = NetworkModification(vptdf, trf)
    @test length(mod.arc_modifications) == 2
end

@testset "NetworkModification: ThreeWindingTransformer via Outage attribute" begin
    sys = PSB.build_system(PSB.PSITestSystems, "case10_radial_series_reductions")
    trf = first(PSY.get_components(PSY.ThreeWindingTransformer, sys))

    # Attach an outage supplemental attribute to the 3WT
    outage = GeometricDistributionForcedOutage(;
        mean_time_to_recovery = 0.0,
        outage_transition_probability = 0.0,
    )
    add_supplemental_attribute!(sys, trf, outage)
    vptdf = VirtualPTDF(sys)

    # Construct modification via Outage path
    mod = NetworkModification(vptdf, sys, outage)
    @test length(mod.arc_modifications) == 3
    @test !isempty(mod.label)

    # Should produce valid PTDF rows
    row = get_post_modification_ptdf_row(vptdf, 1, mod)
    @test length(row) == length(PNM.get_bus_axis(vptdf))
end

@testset "Woodbury correction concurrent across arcs (AppleAccelerate backend)" begin
    # Validates the AA-backend concurrency claim documented in
    # `src/virtual_ptdf_modification.jl`: many tasks calling
    # `apply_woodbury_correction` on a single VirtualPTDF should agree with the
    # serial baseline. The KLU path is exercised by the threaded testsets in
    # `test/test_virtual_modf.jl`; this complements that coverage on the
    # AppleAccelerate path.
    if !PowerNetworkMatrices._has_apple_accelerate_backend()
        @info "Skipping: AppleAccelerate backend not available on this platform."
        return
    end
    if Threads.nthreads() < 2
        @info "Skipping: requires Threads.nthreads() ≥ 2 to exercise concurrent access."
        return
    end

    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14")
    vptdf = VirtualPTDF(sys; linear_solver = "AppleAccelerate")

    arc_ax = PNM.get_arc_axis(vptdf)
    n_arcs = length(arc_ax)
    @test n_arcs ≥ 2

    outaged_arc = arc_ax[1]
    mod = NetworkModification(vptdf, outaged_arc)
    wf = compute_woodbury_factors(vptdf, mod)

    monitored_indices = collect(2:n_arcs)
    serial = [apply_woodbury_correction(vptdf, m, wf) for m in monitored_indices]

    for iter in 1:5
        parallel = Vector{Vector{Float64}}(undef, length(monitored_indices))
        Threads.@threads :dynamic for i in eachindex(monitored_indices)
            parallel[i] = apply_woodbury_correction(vptdf, monitored_indices[i], wf)
        end
        for i in eachindex(monitored_indices)
            @test parallel[i] ≈ serial[i]
        end
    end
end

@testset "NetworkModification: arc susceptance is the key's own, not the bus pair's" begin
    sys = build_antiparallel_chain_segment_system()
    y = Ybus(sys)
    nr = PNM.get_network_reduction_data(y)
    ba = BA_Matrix(y)
    bus_lookup = PNM.get_bus_lookup(ba)
    vptdf = VirtualPTDF(sys)

    pair_arcs = [a for a in PNM.get_arc_axis(nr) if Set(a) == Set([10, 3])]
    @test length(pair_arcs) == 2

    for arc in pair_arcs
        ix = PNM.get_arc_lookup(vptdf)[arc]
        entry = PNM.get_direct_branch_map(nr)[arc]
        # One BA column is one arc key's own participation in the DC network.
        @test isapprox(
            PNM._ba_arc_susceptance(entry, nr),
            ba.data[bus_lookup[arc[1]], ix];
            rtol = 1e-5,
        )
        @test isapprox(PNM._ba_arc_susceptance(entry, nr), 1 / PSY.get_x(entry, u"SU"))

        # With the two sides agreeing, a full-arc outage negates the π-model rather than
        # scaling it by the ratio of the pair total to one twin.
        mod = NetworkModification(vptdf, arc)
        am = only(mod.arc_modifications)
        Y11, Y12, Y21, Y22 = PNM.ybus_branch_entries(entry, nr)
        @test am.delta_y11 ≈ PNM.YBUS_ELTYPE(-Y11)
        @test am.delta_y12 ≈ PNM.YBUS_ELTYPE(-Y12)
        @test am.delta_y21 ≈ PNM.YBUS_ELTYPE(-Y21)
        @test am.delta_y22 ≈ PNM.YBUS_ELTYPE(-Y22)
    end
end

@testset "NetworkModification: grouped degree-two chain leaf trips its whole chain" begin
    sys = build_two_parallel_degree_two_chains()
    reductions = NetworkReduction[
        DegreeTwoReduction(; reduce_reactive_power_injectors = false),
    ]
    vptdf = VirtualPTDF(sys; network_reductions = reductions)
    nr = PNM.get_network_reduction_data(vptdf)
    leaf = PSY.get_component(Line, sys, "L_1_10")

    # Sibling chains collapse into one `BranchesParallel{BranchesSeries}`, so the leaf is
    # filed on the group arc without being a member of the group.
    @test PNM._resolve_branch_arc(nr, leaf) == (:parallel, (1, 3))

    mod = NetworkModification(vptdf, leaf)
    am = only(mod.arc_modifications)
    @test am.arc_index == PNM.get_arc_lookup(vptdf)[(1, 3)]

    bp = PNM.get_parallel_branch_map(nr)[(1, 3)]
    chain = PNM._outaged_group_member(bp, leaf)
    @test any(l === leaf for l in PNM.leaf_components(chain))
    sibling = only(m for m in bp if m !== chain)
    b_arc = PNM._get_arc_susceptances(vptdf)[am.arc_index]
    @test am.delta_b ≈ PNM._ba_arc_susceptance(sibling, nr) - b_arc atol = 1e-12
    @test iszero(am.delta_shift_injection)

    sys_ref = build_two_parallel_degree_two_chains()
    PSY.set_available!(PSY.get_component(Line, sys_ref, "L_1_10"), false)
    ptdf_ref = PTDF(sys_ref; network_reductions = reductions)
    err = 0.0
    for arc in PNM.get_arc_axis(vptdf)
        haskey(PNM.get_arc_lookup(ptdf_ref), arc) || continue
        row = vptdf[arc, mod]
        for (j, bus) in enumerate(PNM.get_bus_axis(vptdf))
            err = max(
                err,
                abs(
                    row[j] -
                    ptdf_ref[
                        PNM.get_arc_lookup(ptdf_ref)[arc],
                        PNM.get_bus_lookup(ptdf_ref)[bus],
                    ],
                ),
            )
        end
    end
    @test err < 1e-12

    # The arc loses exactly the tripped chain's two-port, not one segment's.
    Y11, Y12, Y21, Y22 = PNM.ybus_branch_entries(chain, nr)
    @test am.delta_y11 ≈ PNM.YBUS_ELTYPE(-Y11)
    @test am.delta_y12 ≈ PNM.YBUS_ELTYPE(-Y12)
    @test am.delta_y21 ≈ PNM.YBUS_ELTYPE(-Y21)
    @test am.delta_y22 ≈ PNM.YBUS_ELTYPE(-Y22)

    # The surviving sibling still carries the arc: this is not a full-arc outage.
    @test abs(PNM._get_arc_susceptances(vptdf)[am.arc_index] + am.delta_b) > 1.0

    # A branch nested below the group is not a group member, and the shift injection says so
    # instead of answering with a sign-flipped angle.
    @test_throws ErrorException PNM._member_shift_injection(bp, nr, leaf)
    @test_throws "L_1_10" PNM._member_shift_injection(bp, nr, leaf)
end

@testset "NetworkModification: series-chain member opens on any leaf trip" begin
    # A chain nested inside a `BranchesParallel{BranchesSeries}` group opens the instant one
    # of its leaves trips, unlike a non-chain aggregate, which opens only when all leaves trip.
    sys = build_two_parallel_degree_two_chains()
    reductions = NetworkReduction[
        DegreeTwoReduction(; reduce_reactive_power_injectors = false),
    ]
    vptdf = VirtualPTDF(sys; network_reductions = reductions)
    nr = PNM.get_network_reduction_data(vptdf)
    bp = PNM.get_parallel_branch_map(nr)[(1, 3)]
    chain = first(bp)
    leaf = first(PNM.leaf_components(chain))

    @test !PNM.is_open_after_outage(chain, Set{PSY.ACTransmission}())
    @test PNM.is_open_after_outage(chain, Set{PSY.ACTransmission}([leaf]))
    am = only(NetworkModification(vptdf, leaf).arc_modifications)
    sibling = only(m for m in bp if m !== chain)
    b_arc = PNM._get_arc_susceptances(vptdf)[am.arc_index]
    @test am.delta_b ≈ PNM._ba_arc_susceptance(sibling, nr) - b_arc atol = 1e-12
end

# The largest difference between the rows of `vmodf` under `mod` and the matrix `ptdf2` of a
# rebuild, over the arcs and buses that both hold. Also returns the arcs and buses of `vmodf`
# that `ptdf2` lacks.
function _max_ptdf_error(vmodf, mod, ptdf2)
    arc_lookup2 = PNM.get_arc_lookup(ptdf2)
    bus_lookup2 = PNM.get_bus_lookup(ptdf2)
    bus_lookup = PNM.get_bus_lookup(vmodf)
    dc_err = 0.0
    missing_arcs = 0
    missing_buses = Set{Int}()
    for (i, arc) in enumerate(PNM.get_arc_axis(vmodf))
        if !haskey(arc_lookup2, arc)
            missing_arcs += 1
            continue
        end
        row = vmodf[i, mod]
        for (bus, j) in bus_lookup
            if !haskey(bus_lookup2, bus)
                push!(missing_buses, bus)
                continue
            end
            dc_err = max(dc_err, abs(row[j] - ptdf2[arc_lookup2[arc], bus_lookup2[bus]]))
        end
    end
    return dc_err, missing_arcs, missing_buses
end

# Reference for a trip: the live modification against a rebuild with the branches out of
# service. Returns the modification, the largest PTDF error over the arcs and buses that
# both networks hold, and the largest Ybus error on the base bus axis.
function _trip_against_rebuild(
    build,
    reductions,
    names;
    ybus_check = true,
    skipped_arcs::Int = 0,
    skipped_buses::Int = 0,
)
    sys = build()
    vmodf = VirtualMODF(sys; network_reductions = reductions)
    ybus = Ybus(sys; network_reductions = reductions)
    find(sys, name) = first(
        c for c in PSY.get_components(PSY.ACTransmission, sys) if PSY.get_name(c) == name
    )
    mod = NetworkModification(vmodf, sys, [find(sys, n) for n in names])

    sys2 = build()
    for n in names
        PSY.set_available!(find(sys2, n), false)
    end
    ptdf2 = PTDF(sys2; network_reductions = reductions)
    dc_err, missing_arcs, missing_buses = _max_ptdf_error(vmodf, mod, ptdf2)
    @test missing_arcs == skipped_arcs
    @test length(missing_buses) == skipped_buses

    ac_err = NaN
    if ybus_check
        ybus2 = Ybus(sys2; network_reductions = reductions)
        ax = PNM.get_bus_axis(ybus)
        ax2 = PNM.get_bus_axis(ybus2)
        @assert issubset(ax, ax2)
        Y2 = Matrix{ComplexF64}(ybus2.data)
        keep = [findfirst(==(b), ax2) for b in ax]
        drop = setdiff(eachindex(ax2), keep)
        if !isempty(drop)
            Y2 = Y2[keep, keep] - Y2[keep, drop] * (Y2[drop, drop] \ Y2[drop, keep])
        else
            Y2 = Y2[keep, keep]
        end
        out = Matrix{ComplexF64}(PNM.apply_ybus_modification(ybus, mod))
        ac_err = maximum(abs.(out .- Y2))
    end
    return mod, dc_err, ac_err
end

const _D2_AC =
    NetworkReduction[DegreeTwoReduction(; reduce_reactive_power_injectors = false)]

@testset "NetworkModification: partial trip of a lone chain matches a rebuild" begin
    for name in ("L_10_3", "L_3_10")
        mod, dc_err, ac_err = _trip_against_rebuild(
            build_antiparallel_chain_segment_system, _D2_AC, [name],
        )
        am = only(mod.arc_modifications)
        @test iszero(am.opened)
        @test dc_err < 1e-12
        @test ac_err < 1e-5
    end
end

@testset "NetworkModification: joint trip in two segments is not the sum of single trips" begin
    build = build_two_parallel_segments_chain_system
    mods = Dict{Vector{String}, ArcModification}()
    for names in (["L_1_10"], ["L_10_3"], ["L_1_10", "L_10_3"])
        mod, dc_err, ac_err = _trip_against_rebuild(build, _D2_AC, names)
        am = only(mod.arc_modifications)
        mods[names] = am
        @test iszero(am.opened)
        @test dc_err < 1e-12
        @test ac_err < 1e-5
    end
    joint = mods[["L_1_10", "L_10_3"]]
    @test !isapprox(joint.delta_b, mods[["L_1_10"]].delta_b + mods[["L_10_3"]].delta_b)
    # A trip of both members of one segment opens the chain.
    mod, dc_err, ac_err = _trip_against_rebuild(
        build, _D2_AC, ["L_10_3", "L_3_10"]; skipped_arcs = 1,
    )
    @test only(mod.arc_modifications).opened == 1
    @test dc_err < 1e-12
end

@testset "NetworkModification: partial chain trip inside a parallel group matches a rebuild" begin
    build = build_grouped_chains_with_parallel_segment
    for names in (["L_10_3"], ["L_3_10"])
        mod, dc_err, ac_err = _trip_against_rebuild(build, _D2_AC, names)
        am = only(mod.arc_modifications)
        @test iszero(am.opened)
        @test dc_err < 1e-12
        @test ac_err < 1e-5
    end
    # Chain A stays partly in service and chain B opens.
    mod, dc_err, _ = _trip_against_rebuild(
        build, _D2_AC, ["L_10_3", "L_20_3"]; ybus_check = false,
    )
    @test dc_err < 1e-12
    @test only(mod.arc_modifications).opened == 1
end

@testset "NetworkModification: partial trip of a nested group matches a rebuild" begin
    build = build_antiparallel_chain_segment_nested_parallel_system
    for names in (["L_10_3"], ["L_10_3", "L_10_3_b"])
        mod, dc_err, ac_err = _trip_against_rebuild(build, _D2_AC, names)
        @test iszero(only(mod.arc_modifications).opened)
        @test dc_err < 1e-12
        @test ac_err < 1e-5
    end
    # Every leaf of the mixed segment trips, so the chain opens.
    sys = build()
    vptdf = VirtualPTDF(sys; network_reductions = _D2_AC)
    nr = PNM.get_network_reduction_data(vptdf)
    chain = only(values(PNM.get_series_branch_map(nr)))
    b_old = PNM._finite_series_susceptance(chain, nr)
    leaves = PSY.ACTransmission[
        PSY.get_component(Line, sys, n) for n in ("L_10_3", "L_10_3_b", "L_3_10")
    ]
    am = only(NetworkModification(vptdf, sys, leaves).arc_modifications)
    @test isone(am.opened)
    @test am.delta_b ≈ -b_old rtol = 1e-8
end

@testset "NetworkModification: chain with negative susceptance" begin
    mod, dc_err, ac_err = _trip_against_rebuild(
        build_negative_chain_system, _D2_AC, ["L_10_3"],
    )
    @test iszero(only(mod.arc_modifications).opened)
    @test dc_err < 1e-12
    @test ac_err < 1e-5
    # `L_1_10` is a single-branch segment, so the chain opens.
    mod, dc_err, ac_err = _trip_against_rebuild(
        build_negative_chain_system, _D2_AC, ["L_1_10"]; skipped_arcs = 1,
    )
    @test only(mod.arc_modifications).opened == 1
    @test dc_err < 1e-12
    @test ac_err < 1e-5
    # The kernel reads delta_b as a change of |b|: opening a negative chain gives -|b|.
    sys = build_negative_chain_system()
    vptdf = VirtualPTDF(sys; network_reductions = _D2_AC)
    nr = PNM.get_network_reduction_data(vptdf)
    arc = only(keys(PNM.get_series_branch_map(nr)))
    @test PNM._ba_arc_susceptance(nr, arc) < 0
    am = only(
        NetworkModification(
            vptdf,
            PSY.get_component(Line, sys, "L_1_10"),
        ).arc_modifications,
    )
    @test am.delta_b ≈ -abs(PNM._ba_arc_susceptance(nr, arc))
end

@testset "NetworkModification: Ward equivalent on a negative chain arc matches a rebuild" begin
    reductions = NetworkReduction[
        DegreeTwoReduction(; reduce_reactive_power_injectors = false),
        WardReduction([1, 2, 3, 4]),
    ]
    sys = build_ward_negative_chain_system()
    vptdf = VirtualPTDF(sys; network_reductions = reductions)
    nr = PNM.get_network_reduction_data(vptdf)
    chain = PNM.get_series_branch_map(nr)[(1, 3)]
    @test PNM._finite_series_susceptance(chain, nr) < 0
    @test PNM._ba_arc_susceptance(nr, (1, 3)) > 0
    for (names, opened) in ((["L_1_10"], 1), (["L_10_3"], 0), (["L_3_10"], 0))
        mod, dc_err, _ = _trip_against_rebuild(
            build_ward_negative_chain_system, reductions, names; ybus_check = false,
        )
        @test only(mod.arc_modifications).opened == opened
        @test dc_err < 1e-12
    end
end

@testset "NetworkModification: case10 chain keeps the sign of its susceptance" begin
    sys = PSB.build_system(PSB.PSITestSystems, "case10_radial_series_reductions")
    reductions = NetworkReduction[RadialReduction(), DegreeTwoReduction()]
    vptdf = VirtualPTDF(sys; network_reductions = reductions)
    nr = PNM.get_network_reduction_data(vptdf)
    for name in ("MV-SERIES1-i_1", "MV-SERIES1-i_2")
        line = PSY.get_component(Line, sys, name)
        am = only(NetworkModification(vptdf, line).arc_modifications)
        @test am.delta_b ≈ 15.015015015015024
        @test iszero(am.opened)
    end
    # Winding 3 has a negative reactance, so the chain `(106, 1001)` has b = -540.54.
    chain = PNM.get_series_branch_map(nr)[(106, 1001)]
    @test PNM._finite_series_susceptance(chain, nr) ≈ -540.5405405405405
    trf = first(PSY.get_components(PSY.ThreeWindingTransformer, sys))
    w3 = PNM.ThreeWindingTransformerCircuit(trf, PSY.get_circuits(trf)[3], 3)
    mod = NetworkModification(vptdf, w3)
    am = only(mod.arc_modifications)
    @test am.delta_b ≈ -540.5405405405405
    @test am.opened == 1

    # The winding opens the chain and isolates buses 106 to 108 from the reference bus: rows
    # on the reference island agree with a rebuild, and arcs of the isolated island read zero.
    sys2 = PSB.build_system(PSB.PSITestSystems, "case10_radial_series_reductions")
    trf2 = first(PSY.get_components(PSY.ThreeWindingTransformer, sys2))
    PSY.set_available!(PSY.get_circuits(trf2)[3], false)
    ptdf2 = PTDF(sys2; network_reductions = reductions)
    base_refs = keys(PNM.get_core(vptdf).subnetwork_axes)
    islands = [Set(buses) for (buses, _) in values(ptdf2.subnetwork_axes)]
    reference = only(i for i in islands if !isdisjoint(i, base_refs))
    isolated = only(i for i in islands if isdisjoint(i, base_refs))
    @test issubset(Set([106, 107, 108]), isolated)
    arc_lookup2 = PNM.get_arc_lookup(ptdf2)
    bus_lookup2 = PNM.get_bus_lookup(ptdf2)
    dc_err = 0.0
    for (i, arc) in enumerate(PNM.get_arc_axis(vptdf))
        row = vptdf[i, mod]
        if arc[1] in isolated
            @test all(iszero, row)
        elseif haskey(arc_lookup2, arc)
            for (bus, j) in PNM.get_bus_lookup(vptdf)
                haskey(bus_lookup2, bus) || continue
                expected =
                    bus in reference ? ptdf2[arc_lookup2[arc], bus_lookup2[bus]] : 0.0
                dc_err = max(dc_err, abs(row[j] - expected))
            end
        end
    end
    @test dc_err < 1e-12
end

@testset "NetworkModification: transformer twin in a chain segment matches a rebuild" begin
    for name in ("T_3_10", "L_10_3")
        mod, dc_err, ac_err = _trip_against_rebuild(
            build_transformer_twin_chain_system, _D2_AC, [name],
        )
        @test iszero(only(mod.arc_modifications).opened)
        @test dc_err < 1e-12
        @test ac_err < 1e-5
    end
end

# Two identical phase shifters on the same bus pair, one written each way. Their individual
# two-ports are asymmetric, but the pair's summed off-diagonals are equal, so the pair is
# symmetric only when each member is read in the shared arc frame.
function _mk_antiparallel_identical_pst_system(; alpha = 0.15, x = 0.2, tap = 1.0)
    sys, buses = _mk_bus_system(3)
    function _add_pst!(name, from, to)
        arc = Arc(; from = buses[from], to = buses[to])
        add_component!(sys, arc)
        add_component!(
            sys,
            PSY.TwoWindingTransformer(; input_basis = u"CU",
                name = name,
                circuit = PSY.TransformerCircuit(; input_basis = u"CU",
                    arc = arc, tap = tap, alpha = alpha, available = true,
                    active_power_flow = 0.0, reactive_power_flow = 0.0, rating = 1.0,
                    base_power = 100.0, base_voltage_primary = 230.0, r = 0.0, x = x,
                ),
                magnetizing_shunt = Complex(0.0, 0.0),
            ),
        )
        return nothing
    end
    _add_pst!("PST_A", 1, 2)
    _add_pst!("PST_B", 2, 1)
    arc = Arc(; from = buses[2], to = buses[3])
    add_component!(sys, arc)
    add_component!(
        sys,
        Line(; input_basis = u"CU",
            name = "L23", available = true, active_power_flow = 0.0,
            reactive_power_flow = 0.0, arc = arc, r = 0.0, x = 0.1,
            b = (from = 0.0, to = 0.0), rating = 1.0,
            angle_limits = (min = -1.5, max = 1.5),
        ),
    )
    return sys
end

@testset "NetworkModification: anti-parallel pair is summed in the shared arc frame" begin
    sys = _mk_antiparallel_identical_pst_system()
    y = Ybus(sys)
    nr = PNM.get_network_reduction_data(y)
    ba = BA_Matrix(y)
    bus_lookup = PNM.get_bus_lookup(ba)
    vptdf = VirtualPTDF(sys)

    pair_arcs = [a for a in PNM.get_arc_axis(nr) if Set(a) == Set([1, 2])]
    @test length(pair_arcs) == 2

    # Each member alone is asymmetric; the pair read in one shared frame is symmetric only
    # because `_subset_two_port` transposes the anti-frame twin. Flipping that transpose
    # leaves the sum asymmetric, and nothing else in the suite notices.
    entries = [PNM.get_direct_branch_map(nr)[a] for a in pair_arcs]
    _, pair_Y12, pair_Y21, _ = PNM._subset_two_port(entries, first(pair_arcs), nr)
    @test isapprox(pair_Y12, pair_Y21)

    for arc in pair_arcs
        entry = PNM.get_direct_branch_map(nr)[arc]
        _, own_Y12, own_Y21, _ = PNM.ybus_branch_entries(entry, nr)
        @test own_Y12 != own_Y21
        # A shifter's own column takes the phase-independent component value, and it is that
        # key's alone.
        @test isapprox(
            PNM._ba_arc_susceptance(entry, nr),
            PNM._finite_series_susceptance(entry, nr),
        )
        @test isapprox(
            PNM._ba_arc_susceptance(entry, nr),
            ba.data[bus_lookup[arc[1]], PNM.get_arc_lookup(vptdf)[arc]];
            rtol = 1e-5,
        )

        mod = NetworkModification(vptdf, arc)
        am = only(mod.arc_modifications)
        Y11, Y12, Y21, Y22 = PNM.ybus_branch_entries(entry, nr)
        @test am.delta_y11 ≈ PNM.YBUS_ELTYPE(-Y11)
        @test am.delta_y12 ≈ PNM.YBUS_ELTYPE(-Y12)
        @test am.delta_y21 ≈ PNM.YBUS_ELTYPE(-Y21)
        @test am.delta_y22 ≈ PNM.YBUS_ELTYPE(-Y22)
    end
end

@testset "NetworkModification: negative-susceptance full outage" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14")
    line = PSY.get_component(Line, sys, "Line10")
    PSY.set_r!(line, 0.0u"SU")
    PSY.set_x!(line, -0.1u"SU")
    vptdf = VirtualPTDF(sys)
    nr = PNM.get_network_reduction_data(vptdf)
    arc = PNM.get_arc_tuple(line, nr)

    b_arc = PNM._ba_arc_susceptance(line, nr)
    @test b_arc < 0
    @test PNM._get_arc_susceptances(vptdf)[PNM.get_arc_lookup(vptdf)[arc]] ≈ abs(b_arc)

    mod = NetworkModification(vptdf, line)
    am = only(mod.arc_modifications)
    # -|b| is correct here, not just pinned as-is: arc_sus is always the positive-by-convention
    # DC susceptance magnitude, so -|b| is what cancels it. Using the signed b_arc instead would
    # double-negate on this negative-reactance arc, per the scaling check below.
    @test am.delta_b ≈ -abs(b_arc)
    Y11, Y12, Y21, Y22 = PNM.ybus_branch_entries(line, nr)
    @test am.delta_y11 ≈ PNM.YBUS_ELTYPE(-Y11)
    @test am.delta_y12 ≈ PNM.YBUS_ELTYPE(-Y12)
    @test am.delta_y21 ≈ PNM.YBUS_ELTYPE(-Y21)
    @test am.delta_y22 ≈ PNM.YBUS_ELTYPE(-Y22)

    # The Ybus the outage leaves behind has no trace of the branch. Scaling by `delta_b /
    # b_arc` on a signed `b_arc` returns `+1`, which doubles the branch instead.
    modified = apply_ybus_modification(Ybus(sys), mod)
    bus_lookup = PNM.get_bus_lookup(vptdf)
    f = bus_lookup[arc[1]]
    t = bus_lookup[arc[2]]
    @test abs(modified[f, t]) < 1e-5
end

@testset "Woodbury: negative-susceptance full outage matches the rebuilt network" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14")
    line = PSY.get_component(Line, sys, "Line10")
    PSY.set_r!(line, 0.0u"SU")
    PSY.set_x!(line, -0.1u"SU")
    vptdf = VirtualPTDF(sys)
    mod = NetworkModification(vptdf, line)

    PSY.set_available!(line, false)
    ref = PTDF(sys)
    PSY.set_available!(line, true)

    vmodf = VirtualMODF(sys)
    ctg = ContingencySpec(1, mod)
    vmodf.contingency_cache[1] = ctg
    vmodf_batched = VirtualMODF(sys)
    batched_ctg = ContingencySpec(1, mod)
    populate_cache(vmodf_batched, [batched_ctg]; monitored = PNM.get_arc_axis(ref))

    bus_ax = PNM.get_bus_axis(vptdf)
    for arc in PNM.get_arc_axis(ref)
        expected = [ref[arc, bus] for bus in bus_ax]
        arc_ix = PNM.get_arc_lookup(vptdf)[arc]
        @test isapprox(
            get_post_modification_ptdf_row(vptdf, arc_ix, mod),
            expected;
            atol = 1e-8,
        )
        @test isapprox(vmodf[arc, ctg], expected; atol = 1e-8)
        @test isapprox(vmodf_batched[arc, batched_ctg], expected; atol = 1e-8)
    end
end

# `build_two_parallel_degree_two_chains` with chain A's second segment replaced by a phase
# shifter, so exactly one of the two sibling chains carries an angle.
function _mk_shifted_grouped_chain_system(; alpha = 0.15, pst_x = 0.2)
    sys = _build_degree_two_chain_system([
        (1, 2, 0.0, 0.05, 0.0, 0.0), (2, 3, 0.0, 0.06, 0.0, 0.0),
        (3, 4, 0.0, 0.07, 0.0, 0.0), (4, 1, 0.0, 0.08, 0.0, 0.0),
        (2, 4, 0.0, 0.09, 0.0, 0.0),
        (1, 10, 0.0, 0.10, 0.0, 0.0),
        (1, 20, 0.0, 0.20, 0.0, 0.0), (20, 3, 0.0, 0.21, 0.0, 0.0),
    ])
    arc = Arc(;
        from = PSY.get_component(ACBus, sys, "Bus 10"),
        to = PSY.get_component(ACBus, sys, "Bus 3"),
    )
    add_component!(sys, arc)
    add_component!(
        sys,
        PSY.TwoWindingTransformer(; input_basis = u"CU",
            name = "PST_10_3",
            circuit = PSY.TransformerCircuit(; input_basis = u"CU",
                arc = arc, tap = 1.0, alpha = alpha, available = true,
                active_power_flow = 0.0, reactive_power_flow = 0.0, rating = 1.0,
                base_power = 100.0, base_voltage_primary = 230.0, r = 0.0, x = pst_x,
            ),
            magnetizing_shunt = Complex(0.0, 0.0),
        ),
    )
    return sys
end

@testset "NetworkModification: grouped chain loses its share of the arc shift injection" begin
    sys = _mk_shifted_grouped_chain_system()
    reductions = NetworkReduction[
        DegreeTwoReduction(; reduce_reactive_power_injectors = false),
    ]
    vptdf = VirtualPTDF(sys; network_reductions = reductions)
    nr = PNM.get_network_reduction_data(vptdf)
    bp = PNM.get_parallel_branch_map(nr)[(1, 3)]
    @test length(bp) == 2

    # Only one sibling is shifted, so the whole arc injection is that chain's share. This is
    # the independent oracle: `arc_dc_shift_injection` reaches it through the group's
    # susceptance-weighted equivalent angle, `_member_shift_injection` through the member's
    # own `b·α`, and the two must agree.
    arc_injection = PNM.arc_dc_shift_injection(nr, (1, 3))
    @test arc_injection ≈ 0.5
    @test !iszero(arc_injection)

    shifted = PSY.get_component(PSY.TwoWindingTransformer, sys, "PST_10_3")
    unshifted = PSY.get_component(Line, sys, "L_1_20")

    for leaf in (PSY.get_component(Line, sys, "L_1_10"), shifted)
        am = only(NetworkModification(vptdf, leaf).arc_modifications)
        @test am.delta_shift_injection ≈ -arc_injection
        @test am.delta_b ≈ -1 / (1 / 10.0 + 1 / 5.0)
    end

    # Tripping the unshifted sibling leaves the arc's whole injection in place.
    am = only(NetworkModification(vptdf, unshifted).arc_modifications)
    @test iszero(am.delta_shift_injection)
    @test am.delta_b ≈ -1 / (1 / 5.0 + 1 / (1 / 0.21))
end

@testset "Woodbury correction: buffer form matches allocating form, allocation-free" begin
    builder = () -> PSB.build_system(PSB.PSITestSystems, "c_sys5")
    sys = builder()
    vptdf = VirtualPTDF(sys)
    core = PNM.get_core(vptdf)
    arc_sus = core.arc_susceptances
    arc_axis = PNM.get_arc_axis(vptdf)
    n_arcs = length(arc_axis)
    buf_zm = zeros(4)
    buf_coeff = zeros(4)
    for arcs in ([1], [1, 2], [1, 2, 3])
        mod = NetworkModification(
            "outage_$(join(arcs, "_"))",
            [ArcModification(e, -arc_sus[e]) for e in arcs],
        )
        wf = compute_woodbury_factors(vptdf, mod)
        names = [
            PSY.get_name(br) for br in PSY.get_components(PSY.ACTransmission, sys) if
            _arc_numbers(br) in arc_axis[arcs]
        ]
        islands, _ = _rebuilt_reference_islands(builder, names)
        for m in 1:n_arcs
            m in arcs && continue
            b_pre = arc_sus[m]
            b_post = PNM._post_modification_susceptance(arc_sus, m, wf)
            z0 = vptdf[PNM.get_arc_axis(vptdf)[m], :] ./ b_pre
            expected = PNM._woodbury_correction!(copy(z0), core.BA, b_pre, b_post, m, wf)
            z = copy(z0)
            PNM._woodbury_correction!(z, buf_zm, buf_coeff, core.BA, b_pre, b_post, m, wf)
            @test z == expected
            if !any(island -> first(arc_axis[m]) in island, islands)
                @test all(iszero, apply_woodbury_correction(vptdf, m, wf))
            else
                @test z ≈ apply_woodbury_correction(vptdf, m, wf) atol = 1e-12
            end
            copyto!(z, z0)
            @test (@allocated PNM._woodbury_correction!(
                z, buf_zm, buf_coeff, core.BA, b_pre, b_post, m, wf,
            )) == 0
        end
    end
end

@testset "NetworkModification: BA_Matrix classifies outages like VirtualPTDF" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14")
    ybus = Ybus(sys)
    ba = BA_Matrix(ybus)
    vptdf = VirtualPTDF(ybus)
    @test PNM._get_arc_susceptances(ba) == PNM._get_arc_susceptances(vptdf)
    for line in PSY.get_components(Line, sys)
        outage = PSY.FixedForcedOutage(; outage_status = 1.0)
        PSY.add_supplemental_attribute!(sys, line, outage)
        a = NetworkModification(ba, sys, outage)
        b = NetworkModification(vptdf, sys, outage)
        @test a.arc_modifications == b.arc_modifications
        @test a.shunt_modifications == b.shunt_modifications
        @test a.is_islanding == b.is_islanding
    end
end

# c_sys14 with a lossless series capacitor of reactance `x_scale·x` beside the first line by
# name. With `x_scale > -1` the capacitor outweighs the line and the group's net susceptance
# is negative.
function _c_sys14_with_series_capacitor(x_scale)
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14")
    line = first(sort!(collect(PSY.get_components(Line, sys)); by = PSY.get_name))
    capacitor = Line(;
        input_basis = u"CU",
        name = "series_capacitor",
        available = true,
        active_power_flow = 0.0,
        reactive_power_flow = 0.0,
        arc = PSY.get_arc(line),
        r = 0.0,
        x = x_scale * PSY.get_x(line, u"CU"),
        b = (from = 0.0, to = 0.0),
        rating = 10.0,
        angle_limits = (min = -1.5, max = 1.5),
        base_power = PSY.get_base_power(line),
    )
    PSY.add_component!(sys, capacitor)
    return sys, line
end

@testset "NetworkModification: line beside a series capacitor trips as a rebuild" begin
    for x_scale in (-0.5, -2.0)
        sys, line = _c_sys14_with_series_capacitor(x_scale)
        vptdf = VirtualPTDF(sys)
        vmodf = VirtualMODF(vptdf, sys; automatically_register_outages = false)
        nr = PNM.get_network_reduction_data(vptdf)
        arc = PNM.get_arc_tuple(line, nr)
        @test haskey(PNM.get_parallel_branch_map(nr), arc)
        @test (PNM._ba_arc_susceptance(nr, arc) < 0) == (x_scale > -1)
        mod = NetworkModification(vmodf, sys, [line])

        ref_sys, ref_line = _c_sys14_with_series_capacitor(x_scale)
        PSY.set_available!(ref_line, false)
        ref = PTDF(ref_sys)
        bus_ax = PNM.get_bus_axis(vptdf)
        @test all(
            isapprox(vmodf[a, mod], [ref[a, bus] for bus in bus_ax]; atol = 1e-8) for
            a in PNM.get_arc_axis(ref)
        )
    end
end

# A lossless phase shifter named `name` on `arc`, with reactance `x` in system base.
function _add_test_shifter!(sys, name, arc; alpha, x)
    shifter = PSY.TwoWindingTransformer(; input_basis = u"CU",
        name = name,
        circuit = PSY.TransformerCircuit(; input_basis = u"CU",
            arc = arc, tap = 1.0, alpha = alpha, available = true,
            active_power_flow = 0.0, reactive_power_flow = 0.0, rating = 10.0,
            base_power = PSY.get_base_power(sys),
            base_voltage_primary = PSY.get_base_voltage(PSY.get_from(arc)),
            r = 0.0, x = x,
        ),
        magnetizing_shunt = Complex(0.0, 0.0),
    )
    PSY.add_component!(sys, shifter)
    return shifter
end

@testset "NetworkModification: tripped parallel members resolve the same in any order" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14")
    line = first(sort!(collect(PSY.get_components(Line, sys)); by = PSY.get_name))
    arc = PSY.get_arc(line)
    # These angles make the members' shift injections sum differently by order.
    shifters = PSY.ACTransmission[
        _add_test_shifter!(sys, "shifter_$k", arc; alpha = α, x = 0.1) for
        (k, α) in enumerate((0.01, 0.02, 0.03))
    ]
    vptdf = VirtualPTDF(sys)
    nr = PNM.get_network_reduction_data(vptdf)
    arc_tuple = PNM.get_arc_tuple(line, nr)
    group = PNM.get_parallel_branch_map(nr)[arc_tuple]
    @test length(group) == 4
    orders = ([1, 2, 3], [1, 3, 2], [2, 1, 3], [2, 3, 1], [3, 1, 2], [3, 2, 1])
    terms = [PNM._member_shift_injection(group, nr, m) for m in shifters]
    @test length(unique(sum(terms[order]) for order in orders)) > 1

    arc_lookup = PNM.get_arc_lookup(vptdf)
    b_arc = PNM._get_arc_susceptances(vptdf)[arc_lookup[arc_tuple]]
    mods = [
        PNM._parallel_arc_modification(nr, arc_lookup, arc_tuple, b_arc, shifters[order])
        for order in orders
    ]
    @test all(m == first(mods) for m in mods)
    @test !iszero(first(mods).delta_shift_injection)
    vmodf = VirtualMODF(vptdf, sys; automatically_register_outages = false)
    @test NetworkModification(vmodf, sys, shifters).arc_modifications == (first(mods),)
end

@testset "NetworkModification: entry after outage of every parallel member throws" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14")
    line = first(sort!(collect(PSY.get_components(Line, sys)); by = PSY.get_name))
    shifter =
        _add_test_shifter!(sys, "shifter_all", PSY.get_arc(line); alpha = 0.01, x = 0.1)
    vptdf = VirtualPTDF(sys)
    nr = PNM.get_network_reduction_data(vptdf)
    arc_tuple = PNM.get_arc_tuple(line, nr)
    group = PNM.get_parallel_branch_map(nr)[arc_tuple]
    tripped = Set{PSY.ACTransmission}(PSY.ACTransmission[line, shifter])
    @test_throws "has no member in service" PNM._entry_after_outage(group, tripped)
end
