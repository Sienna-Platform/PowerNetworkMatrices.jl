import HDF5

# Writes the same factor data through the handle writers into a file root or a group.
function _write_query_data!(h)
    core = _five_bus_core(; arc_live_members = [2, 1, 1, 1, 1, 1])
    PMC.write_factor_core(
        h,
        core;
        shift_injection = [0.0, 0.3, 0.0, -0.2, 0.0, 0.1],
        dist_slack = [0.0, 1.0, 1.0, 0.0, 2.0],
    )
    PMC.write_branch_names!(h, ["Line", "Line"], ["a", "b"], [1, 1], [2, 2])
    PMC._write_branch_map!(h, _six_arc_table())
    PMC._write_branch_reduction!(h, _reduction_table())
    mods = _outage_mods(core)
    PMC.write_branch_outages!(
        h, fill("Line", 5), _OUTAGE_NAMES, _OUTAGE_IDS, mods,
        [false, false, true, true, true, true], [1, 2, 1, 0, 0, 0], 6,
    )
    PMC.write_registered_outages!(h, [21, 22], mods[[4, 5]], 6)
    return
end

function _nested_group(h)
    return HDF5.create_group(
        HDF5.create_group(HDF5.create_group(h, "m"), "attachments"),
        "network_factors",
    )
end

@testset "Factor file: group round trip equals file round trip" begin
    mktempdir() do dir
        path = joinpath(dir, "core.h5")
        HDF5.h5open(_write_query_data!, path, "w")
        gpath = joinpath(dir, "outputs.h5")
        HDF5.h5open(h -> _write_query_data!(_nested_group(h)), gpath, "w")
        HDF5.h5open(gpath, "r") do h
            g = h["m/attachments/network_factors"]
            @test !haskey(HDF5.attributes(h), "format_version")
            @test read(HDF5.attributes(g)["format_version"]) == 1
            @test PMC.read_branch_names(g) == PMC.read_branch_names(path)
            @test PMC.read_branch_reductions(g).rows ==
                  PMC.read_branch_reductions(path).rows
            gm = PMC.read_branch_map(g)
            fm = PMC.read_branch_map(path)
            for col in (:kind, :id, :parent, :sign, :b, :alpha, :n_arc)
                @test getfield(gm, col) == getfield(fm, col)
            end
            @test PMC.get_outage_rows(PMC.read_branch_outages(g)) ==
                  PMC.get_outage_rows(PMC.read_branch_outages(path))
            @test PMC.get_outage_ids(PMC.read_branch_outages(g)) ==
                  PMC.get_outage_ids(PMC.read_branch_outages(path))
            @test keys(PMC.read_registered_outages(g)) ==
                  keys(PMC.read_registered_outages(path))
            xg = PMC.read_branch_factors(g; linear_solver = "KLU")
            xf = PMC.read_branch_factors(path; linear_solver = "KLU")
            for id in 101:108
                @test PMC.branch_ptdf_row(xg, id) == PMC.branch_ptdf_row(xf, id)
            end
            budget = PMC.ReadBudget(g)
            @test PMC.read_shift_injection(g, PMC.get_core(xg), budget) ==
                  [0.0, 0.3, 0.0, -0.2, 0.0, 0.1]
        end
    end
end

@testset "Factor file: group errors name the group" begin
    mktempdir() do dir
        gpath = joinpath(dir, "outputs.h5")
        HDF5.h5open(gpath, "w") do h
            g = _nested_group(h)
            PMC.write_factor_core(
                g, _five_bus_core(); shift_injection = zeros(6),
            )
            HDF5.create_group(h, "empty")
        end
        HDF5.h5open(gpath, "r") do h
            @test_throws "at /m/attachments/network_factors has no group branch_reduction" PMC.read_branch_reductions(
                h["m/attachments/network_factors"],
            )
            @test_throws "outputs.h5 at /empty has no entry format_version" PMC.read_branch_factors(
                h["empty"],
            )
        end
        HDF5.h5open(gpath, "r+") do h
            @test_throws "attribute already exists" PMC.write_factor_core(
                h["m/attachments/network_factors"], _five_bus_core();
                shift_injection = zeros(6),
            )
        end
    end
end
