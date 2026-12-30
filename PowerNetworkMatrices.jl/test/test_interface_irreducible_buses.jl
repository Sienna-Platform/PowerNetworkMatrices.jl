@testset "Interface member buses are irreducible" begin
    sys = PSB.build_system(PSB.PSITestSystems, "c_sys5")
    line = first(PSY.get_components(PSY.Line, sys))
    arc = PSY.get_arc(line)
    interface = PSY.TransmissionInterface(;
        name = "iface",
        available = true,
        active_power_flow_limits = (min = -1.0, max = 1.0),
        branches = PSY.Branch[line],
        input_basis = u"CU",
    )
    PSY.add_component!(sys, interface)
    kept = PNM._system_derived_irreducible_buses(sys, false)
    @test PSY.get_number(PSY.get_from(arc)) in kept
    @test PSY.get_number(PSY.get_to(arc)) in kept
end
