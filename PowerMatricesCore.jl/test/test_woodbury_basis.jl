import LinearAlgebra

# Largest entry of `B̃ + U D Uᵀ − B_post` on the live buses, with `B̃` the Schur complement of the
# base Laplacian onto them.
function _five_bus_identity_error(core, basis, out, live)
    n_bus = size(core.BA, 1)
    dead = setdiff(1:n_bus, live)
    B = _five_bus_laplacian(core, Int[])
    B_tilde = B[live, live]
    if !isempty(dead)
        B_tilde -= B[live, dead] * (B[dead, dead] \ B[dead, live])
    end
    U = zeros(n_bus, length(basis))
    for j in 1:length(basis)
        U[basis.p[j], j] += basis.scale[j]
        U[basis.q[j], j] -= basis.scale[j]
    end
    B_post = _five_bus_laplacian(core, out)
    return maximum(abs, B_tilde + U[live, :] * basis.D * U[live, :]' - B_post[live, live])
end

@testset "a singular dead block has no Kron reduction" begin
    # Dead node 3 joined to terminals 1 and 2 by susceptances that cancel.
    @test !first(PMC._kron_component([1, 2], [3], [(1, 3, 2.0), (2, 3, -2.0)]))
    ok, R = PMC._kron_component([1, 2], [3], [(1, 3, 2.0), (2, 3, 2.0)])
    @test ok
    @test R ≈ fill(1.0, 1, 1)
end

@testset "an empty label vector makes every bus live" begin
    @test PMC._live_buses(Int[], [1], 3) == [true, true, true]
    @test PMC._live_buses([1, 1, 3], [1], 3) == [true, true, false]
end

# (open arcs, minimal rank, arc form, buses live after the outage)
const _FIVE_BUS_CASES = [
    ([1], 1, true, [1, 2, 3, 4, 5]),
    ([1, 6], 2, true, [1, 2, 3, 4, 5]),
    ([4, 6], 1, false, [1, 2, 3, 5]),
    ([2, 3, 5], 2, false, [1, 2, 4, 5]),
]

@testset "the five-bus basis has minimal rank and reproduces the outage" begin
    core = _five_bus_core()
    n_bus = size(core.BA, 1)
    for (out, rank, arc_form, live) in _FIVE_BUS_CASES
        mods = _five_bus_outage(out)
        labels = PMC._post_contingency_bus_labels(core.BA, core.arc_susceptances, mods,
            n_bus)
        basis = PMC._woodbury_basis(core, PMC.ArcModification[], fill(true, n_bus), mods,
            PMC._live_buses(labels, [1], n_bus))
        @test length(basis) == rank
        @test basis.arc_form == arc_form
        @test findall(PMC._live_buses(labels, [1], n_bus)) == live
        @test _five_bus_identity_error(core, basis, out, live) < 1e-12
    end
end

@testset "five-bus rows over the minimal-rank basis match a dense post-outage PTDF" begin
    core = _five_bus_core()
    n_arc = size(core.BA, 2)
    for (out, rank, arc_form, live) in _FIVE_BUS_CASES
        wf = PMC._compute_woodbury_factors(core, _five_bus_outage(out))
        @test PMC._woodbury_rank(wf) == rank
        @test wf.basis.arc_form == arc_form
        @test wf.is_islanding == (length(live) < 5)
        expected = _five_bus_dense_ptdf(core, out, live)
        for e in 1:n_arc
            @test PMC.apply_woodbury_correction(core, e, wf) ≈ expected[e, :] atol = 1e-12
            from_bus = first(PMC._arc_ends(core, e))
            @test PMC._outside_reference_islands(core, wf, e) == !(from_bus in live)
        end
    end
end

@testset "five-bus Woodbury flows read zero outside the reference islands" begin
    core = _five_bus_core()
    n_bus, n_arc = size(core.BA)
    out, live = [4, 6], [1, 2, 3, 5]
    wf = PMC._compute_woodbury_factors(core, _five_bus_outage(out))
    p = [b in live ? 0.1 * b : 0.0 for b in 1:n_bus]
    θ = PMC.solve_bus_angles!(zeros(n_bus), core, p)
    flows = PMC.arc_flows!(zeros(n_arc), core, θ, collect(1:n_arc), wf)
    expected = _five_bus_dense_ptdf(core, out, live) * p
    @test flows ≈ expected atol = 1e-12
    @test flows[4] === 0.0 && flows[6] === 0.0
end

@testset "five-bus arc-form factors equal the per-arc assembly bit for bit" begin
    core = _five_bus_core()
    for out in ([1], [1, 6])
        mods = _five_bus_outage(out)
        basis_factors = PMC._compute_woodbury_factors(core, mods)
        per_arc_factors = PMC.with_solver(core.K, core.work_ba_col, core.temp_data,
            core.solver_lock) do K, w, t
            PMC._woodbury_factors_from_Z(
                PMC._base_woodbury_columns(core, K, w, length(t), mods),
                PMC._arc_form_basis(core, mods), core.BA, core.arc_susceptance_signs,
                core.arc_susceptances, mods, PMC._arcs_fully_opened(core, mods);
                post_labels = Int[], reference_labels = Int[])
        end
        @test basis_factors.basis.arc_form
        @test isequal(basis_factors.Z, per_arc_factors.Z)
        @test isequal(basis_factors.W_inv, per_arc_factors.W_inv)
    end
end

@testset "the labeler runs only when a modification removes an arc" begin
    core = _five_bus_core()
    z = zero(ComplexF32)
    halved = [PMC.ArcModification(1, -_FIVE_BUS_B[1] / 2, 0.0, z, z, z, z, 0)]
    no_labels(_, _, _, _) = error("the labeler ran")
    wf = PMC._compute_woodbury_factors(core, halved, no_labels)
    @test !wf.is_islanding
    @test isempty(wf.bus_island_labels) && isempty(wf.reference_labels)
    wf = PMC._compute_woodbury_factors(core, _five_bus_outage([4, 6]))
    @test wf.reference_labels == [wf.bus_island_labels[1]]
end

@testset "a change cannot revive a bus dead on the starting network" begin
    core = _five_bus_core()
    n_bus = size(core.BA, 1)
    start = _five_bus_outage([4, 6])
    start_labels = PMC._post_contingency_bus_labels(core.BA, core.arc_susceptances, start,
        n_bus)
    @test_throws ArgumentError PMC._woodbury_basis(core, start,
        PMC._live_buses(start_labels, [1], n_bus), _five_bus_outage([1]), fill(true, n_bus),
    )
end

# Arcs 1-3 and 2-3 carry susceptance 1; arc 1-2 has an empty BA column.
function _zero_susceptance_core()
    bus_ax = [1, 2, 3]
    arc_ax = [(1, 2), (1, 3), (2, 3)]
    b = [0.0, 1.0, 1.0]
    A = SparseArrays.spzeros(Int8, 3, 3)
    BA = SparseArrays.spzeros(Float64, 3, 3)
    for (e, (f, t)) in enumerate(arc_ax)
        A[e, f] = 1
        A[e, t] = -1
        BA[f, e] = b[e]
        BA[t, e] = -b[e]
    end
    return PMC.FactorCore(
        BA,
        A,
        Set([1]),
        (arc_ax, bus_ax),
        Dict(1 => (copy(arc_ax), copy(bus_ax))),
        ones(Int, 3);
        network_data = nothing,
        linear_solver = "KLU",
        tol = 0.0,
    )
end

@testset "a change to an arc with zero base susceptance is rejected on the node-pair path" begin
    core = _zero_susceptance_core()
    mods = [PMC.ArcModification(1, 1.0), PMC.ArcModification(2, 1.0)]
    @test_throws ErrorException PMC._compute_woodbury_factors(core, mods)
    zero_delta = [PMC.ArcModification(1, 0.0), PMC.ArcModification(2, 1.0)]
    wf = PMC._compute_woodbury_factors(core, zero_delta)
    @test all(isfinite, PMC._apply_woodbury_correction(core, 1, wf))
end

@testset "island labels join an arc that gains susceptance" begin
    core = _zero_susceptance_core()
    mods = [PMC.ArcModification(2, -1.0), PMC.ArcModification(1, 1.0)]
    plain = PMC._post_contingency_bus_labels(core.BA, core.arc_susceptances, mods, 3)
    @test plain[1] != plain[2]
    labels = PMC._island_labels(core, mods, PMC._post_contingency_bus_labels)
    @test labels[1] == labels[2] == labels[3]
    removal_only = PMC._island_labels(core, mods[1:1], PMC._post_contingency_bus_labels)
    @test removal_only[1] != removal_only[2]
end
