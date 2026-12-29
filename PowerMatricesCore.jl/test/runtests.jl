# MKL Pardiso runs on x86_64 Linux and Windows. Its contract tests need the package.
@static if (Sys.ARCH === :x86_64 || Sys.ARCH === :i686) && !Sys.isapple()
    import Pkg
    Pkg.add("Pardiso")
    using Pardiso
end

using Test
using PowerMatricesCore
import PowerMatricesCore as PMC

const TEST_DIR = @__DIR__

include(joinpath(TEST_DIR, "testing_data.jl"))

@testset "PowerMatricesCore" begin
    for f in sort!(readdir(TEST_DIR))
        if startswith(f, "test_") && endswith(f, ".jl")
            @testset "$f" begin
                include(joinpath(TEST_DIR, f))
            end
        end
    end
end
