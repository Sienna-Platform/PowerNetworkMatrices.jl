@testset "Test A, BA, and ABA matrix creation" begin
    # test on 5 and 14 bus system, and RTS.
    for (category, name) in [
        (PSITestSystems, "c_sys5"),
        (PSITestSystems, "c_sys14"),
        (PSISystems, "RTS_GMLC_DA_sys"),
    ]
        sys = PSB.build_system(category, name)
        # at first let's see if factorization flag works
        ABA_no_lu = ABA_Matrix(sys)
        @test isnothing(ABA_no_lu.K)
        # check the is_factorized function
        @test is_factorized(ABA_no_lu) == false
        # factorize the ABA matrix
        ABA_no_lu = factorize(ABA_no_lu)
        @test is_factorized(ABA_no_lu) == true
        # get the ABA matrix with the current method
        ABA_lu = ABA_Matrix(sys; factorize = true)
        # check the is_factorized function
        @test is_factorized(ABA_no_lu) == true
        # evaluate if the ABA matrix is correct
        A = IncidenceMatrix(sys)
        BA = BA_Matrix(sys)
        ABA_2 = transpose(A.data) * BA.data'
        @test isapprox(
            ABA_lu.data,
            ABA_2[
                setdiff(1:end, PNM.get_ref_bus_position(A)),
                setdiff(1:end, PNM.get_ref_bus_position(A)),
            ],
            atol = 1e-8,
        )

        # evaluate if the LU factorization evaluates a correct PTDF matrix
        ptdf_1 = PTDF(sys)
        Ix = Matrix(1.0I, size(ABA_lu.data, 1), size(ABA_lu.data, 1))
        ABA_inv = ABA_lu.K \ Ix
        ptdf_2 = BA.data[setdiff(1:end, PNM.get_ref_bus_position(A)), :]' * ABA_inv
        @test isapprox(
            ptdf_1.data[setdiff(1:end, PNM.get_ref_bus_position(A)), :],
            ptdf_2',
            atol = 1e-8,
        )
    end
end

@testset "Test BA and ABA matrix indexing" begin
    sys = PSB.build_system(PSB.PSISystems, "RTS_GMLC_DA_sys")

    # get the matrices
    ba = BA_Matrix(sys)
    aba = ABA_Matrix(sys)

    # check if indexing for the BA is correct (row and column indices)
    # ba matrix is stored as transposed
    for i in 1:size(ba, 2)
        for j in 1:size(ba, 1)
            @test isapprox(ba[i, j], ba.data[j, i])
        end
    end
    # check if indexing for the BA is correct (line names and bus numbers)
    lookup1 = PNM.get_lookup(ba)
    for i in axes(ba, 2)
        for j in axes(ba, 1)
            @test isapprox(ba[i, j], ba.data[lookup1[1][j], lookup1[2][i]])
        end
    end

    # check indexing for the ABA matrix
    lookup2 = aba.lookup[1]
    for i in axes(aba, 1)
        @test aba[i, :] == aba.data[lookup2[i], :]
    end

    # test if error is correctly thrown when ref bus is called
    buses = get_components(PSY.ACBus, sys)
    rb = [bus for bus in buses if get_bustype(bus) == PSY.ACBusTypes.REF][1]
    @test_throws ErrorException aba[rb, :]
end

@testset "BA/ABA: degenerate net series admittance stays finite" begin
    # b = 1 / imag(1 / Yt) blows up for two degenerate parallel combinations; both must give
    # finite b = 0. Case 1: admittances cancel (Yt = 0 -> NaN). Case 2: reactances cancel but
    # resistance does not (Yt purely real -> imag(1 / Yt) = 0 -> Inf).
    for member_rx in (
        [(0.0, 0.1), (0.0, -0.1)],     # case 1: Yt = 0
        [(0.01, 0.1), (0.01, -0.1)],   # case 2: zero net reactance, nonzero conductance
    )
        ybus = Ybus(_mk_parallel_cancel_sys(member_rx))
        @test all(isfinite, BA_Matrix(ybus).data.nzval)
        @test all(isfinite, ABA_Matrix(ybus; factorize = false).data.nzval)
    end
end

@testset "BA: phase-shifting transformer susceptance ignores the phase angle" begin
    # A phase shifter's off-diagonal Ybus is asymmetric, so a single entry folds α into b. BA
    # must match the phase-independent PNM.get_series_susceptance = 1/(a x): b independent of α.
    function _mk_pst_sys(α)
        sys, buses = _mk_bus_system(3)
        arc12 = Arc(; from = buses[1], to = buses[2])
        add_component!(sys, arc12)
        _add_test_line!(sys, "L12", arc12, 0.0, 0.1)
        arc23 = Arc(; from = buses[2], to = buses[3])
        add_component!(sys, arc23)
        pst = PSY.TwoWindingTransformer(; input_basis = u"CU",
            name = "PST23",
            circuit = PSY.TransformerCircuit(; input_basis = u"CU",
                available = true,
                arc = arc23,
                tap = 1.05,
                alpha = α,
                r = 0.01,
                x = 0.2,
                active_power_flow = 0.0,
                reactive_power_flow = 0.0,
                rating = 1.0,
                base_power = 100.0,
                base_voltage_primary = 1.0,
            ),
            magnetizing_shunt = 0.0,
        )
        add_component!(sys, pst)
        return sys, pst
    end

    # b for the PST arc (2, 3): BA.data is bus x arc, so the (from-bus, arc) entry holds +b.
    function _pst_susceptance(sys)
        ba = BA_Matrix(Ybus(sys))
        bus_lookup, arc_lookup = PNM.get_lookup(ba)
        return ba.data[bus_lookup[2], arc_lookup[(2, 3)]]
    end

    _, pst = _mk_pst_sys(0.0)
    target = PNM.get_series_susceptance(pst, u"SU")  # 1 / (tap * x) = 1 / (1.05 * 0.2)
    for α in (0.0, 0.3, -0.5)
        sys, _ = _mk_pst_sys(α)
        b = _pst_susceptance(sys)
        @test isfinite(b)
        @test isapprox(abs(b), target; rtol = sqrt(eps(real(YBUS_ELTYPE))))
    end
end

@testset "property: component susceptance agrees with the Ybus-derived value" begin
    # Catches a component-side `Inf` where Ybus holds a substituted finite value.
    systems = Dict(
        "case10_radial" => PSB.build_system(
            PSB.PSITestSystems, "case10_radial_series_reductions"),
        "zi_parallel" => _mk_zi_parallel_sys([(0.0, 0.0), (0.0, 0.1)]),
        "lossy_parallel" => build_lossy_parallel_ward_system(),
    )
    # Every arc can `continue`, so without this the sweep could pass with no assertions run.
    checked = 0
    checked_groups = 0
    for (label, sys) in systems
        pins = label == "zi_parallel" ? [2, 3] : Int[]
        ybus = Ybus(sys; irreducible_components = bus_number_selector(pins))
        nr = get_network_reduction_data(ybus)
        bus_lookup = PNM.get_bus_lookup(ybus)
        direct_map = PNM.get_direct_branch_map(nr)
        parallel_map = PNM.get_parallel_branch_map(nr)
        ba = BA_Matrix(ybus)
        ba_b = PNM._get_arc_susceptances(ba)
        ba_lookup = PNM.get_arc_lookup(ba)
        for arc in PNM.get_arc_axis(nr)
            # A parallel group's DC susceptance sums its members' 1/x and ignores resistance,
            # as the DC model does for parallel branches. The two-port of the group differs
            # when the members' r/x ratios differ.
            if haskey(parallel_map, arc)
                @test ba_b[ba_lookup[arc]] ≈
                      sum(m -> PNM._finite_series_susceptance(m, nr), parallel_map[arc])
                checked_groups += 1
                continue
            end
            entry = last(PNM._resolve_arc_entry(nr, arc))
            b_component = PNM._finite_series_susceptance(entry, nr)
            @test isfinite(b_component)
            i = PNM.get_bus_index(arc[1], bus_lookup, nr)
            j = PNM.get_bus_index(arc[2], bus_lookup, nr)
            Y_ft = -1 * ybus.data[i, j]
            Y_tf = -1 * ybus.data[j, i]
            Y_ft != Y_tf && continue                # phase shifter: b is angle-independent
            iszero(Y_ft) && continue                # cancelling parallel reactances
            # The two-port identity holds for a single direct branch, where
            # `imag(1/Y_ft) == x` regardless of `r`.
            haskey(direct_map, arc) || continue
            x_eq = imag(1 / Y_ft)
            iszero(x_eq) && continue
            @test (1 / x_eq) ≈ b_component rtol = 1e-5
            checked += 1
        end
    end
    @test checked > 0
    @test checked_groups > 0
end

@testset "Test show for A, BA and ABA matrix" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys5")

    a = IncidenceMatrix(sys)
    ba = BA_Matrix(sys)
    aba = ABA_Matrix(sys)

    for mat in [a, ba, aba]
        test_value = false
        try
            show(@eval $mat)
            test_value = true
        catch err
            @error err
            test_value = false
        end
        @test test_value
    end
end

@testset "BA: an unresolvable arc errors instead of dropping out" begin
    # b = 0.0 is a legitimate value (r > 0, x = 0), so a miss must throw.
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14")
    nr = get_network_reduction_data(Ybus(sys))
    absent = (typemax(Int) - 1, typemax(Int))
    @test !haskey(PNM.get_direct_branch_map(nr), absent)
    @test !haskey(PNM.get_parallel_branch_map(nr), absent)
    @test_throws ArgumentError PNM._ba_arc_susceptance(nr, absent)
end

@testset "BA/ABA: an anti-parallel pair is counted once per arc key" begin
    # Both twins keep their own key and survive to BA.
    sys = build_antiparallel_chain_segment_system()
    # (from, to, x), exactly as the fixture writes them.
    edges = [
        (1, 2, 0.05), (2, 3, 0.06), (3, 4, 0.07), (4, 1, 0.08), (2, 4, 0.09),
        (1, 10, 0.10), (10, 3, 0.11), (3, 10, 0.17),
    ]
    ybus = Ybus(sys)
    nr = get_network_reduction_data(ybus)
    ba = BA_Matrix(ybus)
    aba = ABA_Matrix(ybus)
    bus_lookup, arc_lookup = PNM.get_lookup(ba)

    @test length([a for a in PNM.get_arc_axis(nr) if Set(a) == Set([10, 3])]) == 2
    for (f, t, x) in edges
        @test ba.data[bus_lookup[f], arc_lookup[(f, t)]] ≈ 1 / x
        @test ba.data[bus_lookup[t], arc_lookup[(f, t)]] ≈ -1 / x
    end

    # Independent oracle: B' assembled straight from the fixture's reactances.
    bus_ax = PNM.get_bus_axis(ba)
    ix = Dict(b => i for (i, b) in enumerate(bus_ax))
    B = zeros(length(bus_ax), length(bus_ax))
    for (f, t, x) in edges
        B[ix[f], ix[f]] += 1 / x
        B[ix[t], ix[t]] += 1 / x
        B[ix[f], ix[t]] -= 1 / x
        B[ix[t], ix[f]] -= 1 / x
    end
    @test aba[10, 3] ≈ -(1 / 0.11 + 1 / 0.17)
    ref_bus = only(PNM.get_ref_bus(aba))
    non_ref = [b for b in bus_ax if b != ref_bus]
    for p in non_ref, q in non_ref
        @test aba[p, q] ≈ B[ix[p], ix[q]]
    end

    # DC sensitivities off the same oracle: θ = B'⁻¹ p with the reference angle pinned to 0.
    X = zeros(length(bus_ax), length(bus_ax))
    keep = [ix[b] for b in non_ref]
    X[keep, keep] = inv(B[keep, keep])
    ptdf = PTDF(sys)
    for (f, t, x) in edges, n in bus_ax
        @test isapprox(
            getindex(ptdf, (f, t), n),
            (X[ix[f], ix[n]] - X[ix[t], ix[n]]) / x;
            atol = 1e-8,
        )
    end
end

@testset "ABA_Matrix factorizes with the requested backend" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14")
    aba_klu = ABA_Matrix(sys; factorize = true, linear_solver = "KLU")
    @test typeof(aba_klu.K) == PNM.KLULinSolveCache{Float64, Int64}
    @test is_factorized(aba_klu)
    b = collect(range(1.0, 2.0; length = size(aba_klu.data, 1)))
    x_klu = copy(b)
    PNM.solve!(aba_klu.K, x_klu)
    @test isapprox(aba_klu.data * x_klu, b; atol = 1e-10)

    # Default is unchanged: KLU.
    @test typeof(ABA_Matrix(sys; factorize = true).K) ==
          PNM.KLULinSolveCache{Float64, Int64}
    # Unsupported backends fail loudly at construction.
    @test_throws ErrorException ABA_Matrix(sys; factorize = true, linear_solver = "Dense")
    @test_throws ErrorException ABA_Matrix(sys; factorize = true, linear_solver = "bogus")

    if PNM._has_apple_accelerate_backend()
        aba_aa = ABA_Matrix(sys; factorize = true, linear_solver = "AppleAccelerateLU")
        @test typeof(aba_aa.K) == PNM.AAFactorCache{Float64}
        @test is_factorized(aba_aa)
        x_aa = copy(b)
        PNM.AccelerateWrapper.solve!(aba_aa.K, x_aa)
        @test isapprox(x_aa, x_klu; atol = 1e-10)
        # LODF(A, ABA, BA) needs a KLU factorization: loud, actionable error.
        A = IncidenceMatrix(sys)
        BA = BA_Matrix(sys)
        err = try
            LODF(A, aba_aa, BA)
            nothing
        catch e
            e
        end
        @test typeof(err) == ErrorException
        @test occursin("linear_solver = \"KLU\"", err.msg)
    else
        @info "Skipped AppleAccelerate ABA tests (backend unavailable on this platform)"
    end
end

@testset "ABA_Matrix factorizes with MKLPardiso" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14")
    if !PNM._has_mkl_pardiso_ext()
        @test_throws ErrorException ABA_Matrix(
            sys;
            factorize = true,
            linear_solver = "MKLPardiso",
        )
    elseif Pardiso.mkl_is_available()
        aba_klu = ABA_Matrix(sys; factorize = true, linear_solver = "KLU")
        aba_p = ABA_Matrix(sys; factorize = true, linear_solver = "MKLPardiso")
        @test typeof(aba_p.K) == PNM.PardisoLinSolveCache{Float64}
        @test is_factorized(aba_p)
        b = collect(range(1.0, 2.0; length = size(aba_p.data, 1)))
        x_p = copy(b)
        PNM.solve!(aba_p.K, x_p)
        x_klu = copy(b)
        PNM.solve!(aba_klu.K, x_klu)
        @test isapprox(x_p, x_klu; atol = 1e-10)
        err = try
            LODF(IncidenceMatrix(sys), aba_p, BA_Matrix(sys))
            nothing
        catch e
            e
        end
        @test typeof(err) == ErrorException
        @test occursin("linear_solver = \"KLU\"", err.msg)
    end
end
