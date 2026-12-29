_platform(;
    apple = false,
    macos = v"0",
    arch = :x86_64,
    mkl_extension = false,
    mkl_library = false,
) = (; apple, macos, arch, mkl_extension, mkl_library)

@testset "backend platform rules" begin
    aa = PMC.AppleAccelerateLUSolver()
    mkl = PMC.MKLPardisoSolver()
    needs = PMC._missing_requirement

    @test isempty(needs(PMC.KLUSolver(), _platform(; arch = :aarch64)))
    @test isempty(needs(PMC.DenseSolver(), _platform(; arch = :aarch64)))

    @test occursin("needs macOS", needs(aa, _platform()))
    @test occursin("15.5 or newer", needs(aa, _platform(; apple = true, macos = v"15.4")))
    @test isempty(needs(aa, _platform(; apple = true, macos = v"15.5")))

    ready = (; mkl_extension = true, mkl_library = true)
    @test occursin("x86_64", needs(mkl, _platform(; arch = :aarch64, ready...)))
    @test occursin("import Pardiso", needs(mkl, _platform()))
    @test occursin("MKL library", needs(mkl, _platform(; mkl_extension = true)))
    @test isempty(needs(mkl, _platform(; ready...)))
end

@testset "linear_solver_backend on this computer" begin
    @test PMC.linear_solver_backend("KLU") === PMC.KLUSolver()
    @test PMC.linear_solver_backend(PMC.DenseSolver()) === PMC.DenseSolver()
    @test PMC.is_available(PMC.linear_solver_backend())
    @test_throws "Unsupported linear solver" PMC.linear_solver_backend("nope")
    aa = PMC.AppleAccelerateLUSolver()
    if !PMC.is_available(aa)
        @test_throws "AppleAccelerateLU backend needs" PMC.linear_solver_backend(aa)
    end
    @test PMC.supports_concurrent_use(PMC.KLUSolver())
    @test !PMC.supports_concurrent_use(aa)
    @test !PMC.supports_concurrent_use(PMC.MKLPardisoSolver())
end
