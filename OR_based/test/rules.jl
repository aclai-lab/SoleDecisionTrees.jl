using Test
using OR_based
const ORB = OR_based

# --- Literals ---
@testset "Literal" begin
    l = @inferred ORB.Literal(1, <, 0.3)
    @test l isa ORB.Literal{Float64}
    @test (l.j, l.lt, l.θ) == (1, true, 0.3)

    l = ORB.Literal(2, >, 0.7)
    @test (l.j, l.lt, l.θ) == (2, false, 0.7)

    # integer or rational thresholds become floats, indices of any type become Int
    @test ORB.Literal(3, >, 1).θ === 1.0
    @test ORB.Literal(3, <, 1 // 2).θ === 0.5
    @test ORB.Literal(Int8(4), <, 0.1).j isa Int
    @test ORB.Literal(1, <, 0.5f0) isa ORB.Literal{Float32}

    # only < and >
    for op in (≤, ≥, ==, !=, +)
        @test_throws MethodError ORB.Literal(1, op, 0.5)
    end
end

# --- Rules ---
@testset "Rule" begin
    r = Rule(:a => [[(1, <, 0.3)], [(1, >, 0.6), (2, <, 0.1)]])
    @test r isa Rule{Symbol,Float64}
    @test r.class === :a
    @test length(r.dnf) == 2
    @test length.(r.dnf) == [1, 2]
    @test r.dnf[2][1] == ORB.Literal(1, false, 0.6)
    @test r.dnf[2][2] == ORB.Literal(2, true, 0.1)

    # a rule is already a rule
    @test Rule(r) === r

    # labels of any type
    @test Rule("setosa" => [[(3, <, 2.5)]]) isa Rule{String,Float64}
    @test Rule(1 => [[(1, >, 0)]]) isa Rule{Int,Float64}
    @test Rule(true => [[(1, >, 0)]]) isa Rule{Bool,Float64}

    # mixed integer and float thresholds in the same conjunction
    r = Rule(:b => [[(1, <, 1), (2, >, 0.5)]])
    @test r isa Rule{Symbol,Float64}
    @test all(l.θ isa Float64 for l in r.dnf[1])

    # interval on the same feature: two literals
    r = Rule(:c => [[(1, >, 0.2), (1, <, 0.4)]])
    @test [l.lt for l in r.dnf[1]] == [false, true]

    # broadcasting over a vector of pairs
    rs = Rule.([:a => [[(1, <, 0.3)]], :b => [[(1, >, 0.7)]]])
    @test rs isa Vector{Rule{Symbol,Float64}}

    @test_throws MethodError Rule(:a => [[(1, ≤, 0.3)]])
end

# --- Data checks ---
@testset "check_args" begin
    X = rand(10, 3)
    y = rand([:a, :b], 10)
    y[1], y[2] = :a, :b

    @test ORB.check_args(X, y, Rule[]) === nothing
    @test ORB.check_args(X, y, [Rule(:a => [[(3, <, 0.5)]])]) === nothing

    @test_throws DimensionMismatch ORB.check_args(X, y[1:9], Rule[])
    @test_throws DimensionMismatch ORB.check_args(X[1:5, :], y, Rule[])
    @test_throws ArgumentError ORB.check_args(X, y, [Rule(:a => [[(0, <, 0.5)]])])
    @test_throws ArgumentError ORB.check_args(X, y, [Rule(:a => [[(4, <, 0.5)]])])
    @test_throws ArgumentError ORB.check_args(X, y, [Rule(:z => [[(1, <, 0.5)]])])
    # the error can be in any literal of the DNF
    @test_throws ArgumentError ORB.check_args(X, y, [Rule(:a => [[(1, <, 0.5)], [(2, >, 0.1), (9, <, 0.2)]])])
    # label type differs from y's
    @test_throws ArgumentError ORB.check_args(X, y, [Rule("a" => [[(1, <, 0.5)]])])
end
