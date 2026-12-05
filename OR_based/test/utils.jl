using Test
using OR_based
const ORB = OR_based

# --- Ancestors ---
@testset "ancestors" begin
    # example from the thesis (D = 2): AL(5) = {1}, AR(5) = {2}
    @test ORB.ancestors(5) == ([1], [2])
    @test ORB.ancestors(4) == ([2, 1], Int[])
    @test ORB.ancestors(6) == ([3], [1])
    @test ORB.ancestors(7) == (Int[], [3, 1])
    @test ORB.ancestors(1) == (Int[], Int[])
    # D = 3: 10 = (1010)₂, read bottom-up: left, right, left
    @test ORB.ancestors(10) == ([5, 1], [2])

    for D in 1:6, t in 2^D:2^(D+1)-1
        AL, AR = ORB.ancestors(t)
        A = sort([AL; AR])
        # exactly D ancestors, i.e. the path from the root
        @test length(A) == D
        @test A == sort([t >> s for s in 1:D])
        # the deepest left ancestor (2.18) is the maximum of AL
        isempty(AL) || @test maximum(AL) == first(AL)
    end
end

# --- Normalization ---
@testset "normalize" begin
    X = [1.0 5 -2; 3 5 0; 2 5 2]
    Xn, lo, span = ORB.normalize(X, Float64)
    @test Xn ≈ [0 0 0; 1 0 0.5; 0.5 0 1]
    @test lo == [1, 5, -2]
    # constant feature: span 1 to avoid dividing by zero
    @test span == [2, 1, 4]
    # maps back to the original scale
    @test lo' .+ Xn .* span' ≈ X

    Xn, lo, span = ORB.normalize(rand(Int, 50, 3) .% 100, Float32)
    @test Xn isa Matrix{Float32} && lo isa Vector{Float32} && span isa Vector{Float32}
    @test all(0 .≤ Xn .≤ 1)
    @test vec(minimum(Xn; dims=1)) == zeros(3)
    @test vec(maximum(Xn; dims=1)) ≈ ones(3)

    # works with views and non-dense matrices too
    V = view(rand(20, 6), :, 2:4)
    @test ORB.normalize(V, Float64)[1] ≈ ORB.normalize(Matrix(V), Float64)[1]
end

# --- Epsilon ---
@testset "min_gaps" begin
    @test ORB.min_gaps(reshape([0.0, 0.5, 0.5, 1.0], :, 1)) == [0.5]     # duplicates do not count
    @test ORB.min_gaps(reshape([1.0, 0.0, 0.3, 0.1], :, 1)) ≈ [0.1]      # order does not matter
    @test ORB.min_gaps(reshape([0.0, 0.0, 0.0], :, 1)) == [1.0]          # constant feature
    @test ORB.min_gaps(reshape([0.0], :, 1)) == [1.0]                    # a single point
    @test ORB.min_gaps([0.0 0; 0.25 1; 1 0.2]) ≈ [0.25, 0.2]

    # matches definition (2.2)
    Xn = ORB.normalize(rand(1:20, 40, 4), Float64)[1]
    gaps = [minimum(filter(>(0), diff(sort(Xn[:, j]))); init=1.0) for j in 1:4]
    @test ORB.min_gaps(Xn) ≈ gaps

    @test ORB.min_gaps(Float32[0 0; 1 1]) isa Vector{Float32}
    # no allocation inside the loop: only ϵ and the buffer
    Xn = rand(1000, 10)
    ORB.min_gaps(Xn)
    @test (@allocated ORB.min_gaps(Xn)) < 2 * sizeof(Xn) ÷ 10
end
