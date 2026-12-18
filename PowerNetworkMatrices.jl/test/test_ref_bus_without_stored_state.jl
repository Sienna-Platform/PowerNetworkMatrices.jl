@testset "Ybus and find_subnetworks on a REF-bus system without stored bus angles" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys5")
    refs = [
        get_number(b) for b in get_components(ACBus, sys) if
        get_bustype(b) == ACBusTypes.REF
    ]
    @test length(refs) == 1

    ybus = Ybus(sys)
    @test size(ybus.data, 1) == length(get_components(ACBus, sys))

    subnetworks = find_subnetworks(sys)
    @test collect(keys(subnetworks)) == refs
    @test Set(only(values(subnetworks))) ==
          Set(get_number(b) for b in get_components(ACBus, sys))
end

@testset "An island with two swing buses is keyed by the smallest-numbered swing" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys5")
    original_ref = only(
        get_number(b) for b in get_components(ACBus, sys) if
        get_bustype(b) == ACBusTypes.REF
    )
    second_ref = minimum(
        get_number(b) for b in get_components(ACBus, sys) if
        get_number(b) != original_ref
    )
    @test second_ref < original_ref
    set_bustype!(get_component(ACBus, sys, "nodeA"), ACBusTypes.REF)
    swings = Set([original_ref, second_ref])
    @test Set(
        get_number(b) for b in get_components(ACBus, sys) if
        get_bustype(b) == ACBusTypes.REF
    ) == swings

    subnetworks = find_subnetworks(sys)
    @test collect(keys(subnetworks)) == [second_ref]
    @test issubset(swings, only(values(subnetworks)))

    ybus = Ybus(sys)
    @test PNM.get_ref_bus(ybus) == [second_ref]
    @test only(values(ybus.subnetwork_axes))[1] ⊇ swings
end

@testset "Ward reduction builds equivalent arcs without flow fields" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys14")
    study_buses = [1, 2, 3, 4, 5]
    ybus = Ybus(sys; network_reductions = NetworkReduction[WardReduction(study_buses)])
    nrd = get_network_reduction_data(ybus)
    @test !isempty(nrd.added_arc_impedance_map)
    for (_, equiv) in nrd.added_arc_impedance_map
        @test equiv isa PSY.GenericArcImpedance
    end
end
