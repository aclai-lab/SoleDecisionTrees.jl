using Test
using OR_based
const ORB = OR_based

const HiGHS = ORB.HiGHS   # a package dependency, not a test one

# --- Default ---
@testset "ORSetup default" begin
    s = @inferred ORSetup()

    @test s isa ORSetup{Float64,typeof(HiGHS.Optimizer)}
    @test s isa ORB.AbstractORSetup
    @test s.D == 2
    @test s.Nmin == 1
    @test s.α == 0
    @test s.time_limit == Inf
    @test s.silent
    @test s.optimizer === HiGHS.Optimizer
end

# --- Parameters ---
@testset "ORSetup parameters" begin
    s = ORSetup(D=4, Nmin=5, α=0.01, time_limit=30, silent=false)
    @test (s.D, s.Nmin, s.α, s.time_limit, s.silent) == (4, 5, 0.01, 30.0, false)

    # integers of any type become Int, reals the resolution type
    s = ORSetup(D=Int32(3), Nmin=UInt8(2), α=1 // 10, time_limit=10)
    @test s.D isa Int && s.D == 3
    @test s.Nmin isa Int && s.Nmin == 2
    @test s.α isa Float64 && s.α ≈ 0.1
    @test s.time_limit isa Float64

    # allowed edge cases
    @test_nowarn ORSetup(D=1)
    @test_nowarn ORSetup(Nmin=0)
    @test_nowarn ORSetup(α=0)
end

@testset "ORSetup resolution" begin
    for T in (Float16, Float32, Float64)
        s = ORSetup(resolution=T, α=0.5, time_limit=7)
        @test s isa ORSetup{T}
        @test s.α isa T && s.α == T(0.5)
        @test s.time_limit isa T && s.time_limit == T(7)
    end
end

# --- Checks ---
@testset "ORSetup checks" begin
    @test_throws ArgumentError ORSetup(D=0)
    @test_throws ArgumentError ORSetup(D=-3)
    @test_throws ArgumentError ORSetup(Nmin=-1)
    @test_throws ArgumentError ORSetup(α=-0.1)
    @test_throws ArgumentError ORSetup(time_limit=0)
    @test_throws ArgumentError ORSetup(time_limit=-5)

    # wrong types: a dispatch error, not a value error
    @test_throws TypeError ORSetup(D=2.5)
    @test_throws TypeError ORSetup(resolution=Int)
    @test_throws TypeError ORSetup(silent=1)

    @test ORB.check_params(2, 1, 0.0, Inf) === nothing
end
