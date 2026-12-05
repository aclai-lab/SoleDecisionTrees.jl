using Test
using OR_based
const ORB = OR_based

# --- Hand-built tree ---
#        x1 < 0.5
#       /        \
#   x2 < 0.3    (node 3 does not split: all right)
#   /     \       /    \
#  :a     :b    :c     :d
tr = ORB.ORTree([1, 2, 0], [0.5, 0.3, 0.0], [:a, :b, :c, :d])

@testset "ORTree structure" begin
    @test tr isa ORB.ORTree{Float64,Symbol}
    @test tr isa ORB.AbstractORTree
    @test isconcretetype(typeof(tr))
    @test !ismutable(tr)
    # complete tree: 2^D - 1 branch nodes and 2^D leaves
    @test length(tr.label) == length(tr.feature) + 1
end

@testset "predict on a point" begin
    @test predict(tr, [0.2, 0.1]) === :a
    @test predict(tr, [0.2, 0.9]) === :b
    @test predict(tr, [0.9, 0.1]) === :d
    @test predict(tr, [0.9, 0.9]) === :d
    # the leaf under the left branch of a non-splitting node is unreachable
    @test all(predict(tr, rand(2)) !== :c for _ in 1:1000)
    # the comparison is strict on the left: x = threshold goes right
    @test predict(tr, [0.5, 0.1]) === :d
    @test predict(tr, [0.2, 0.3]) === :b
    @test predict(tr, [prevfloat(0.5), 0.1]) === :a
    # also outside [0,1] and with views or other types
    @test predict(tr, [-100.0, -100.0]) === :a
    @test predict(tr, [100, 100]) === :d
    @test predict(tr, view([0.0, 0.2, 0.1], 2:3)) === :a
    @test predict(tr, Float32[0.2, 0.9]) === :b
    @test (@inferred predict(tr, [0.2, 0.1])) === :a
end

@testset "predict on a matrix" begin
    X = [0.2 0.1; 0.2 0.9; 0.9 0.1; 0.5 0.0]
    ŷ = @inferred predict(tr, X)
    @test ŷ isa Vector{Symbol}
    @test ŷ == [:a, :b, :d, :d]
    @test predict(tr, zeros(0, 2)) == Symbol[]
    # consistent with row-wise prediction
    Z = rand(500, 2)
    @test predict(tr, Z) == [predict(tr, z) for z in eachrow(Z)]
end

@testset "degenerate trees" begin
    # no split: everything in the last leaf
    t0 = ORB.ORTree([0, 0, 0], zeros(3), ["x", "y", "z", "w"])
    @test all(predict(t0, randn(2)) == "w" for _ in 1:100)

    # depth 1
    t1 = ORB.ORTree([2], [10.0], [1, 2])
    @test predict(t1, [0, 9.99]) == 1
    @test predict(t1, [0, 10]) == 2
    @test predict(t1, [1 5; 1 50]) == [1, 2]

    # depth 3, only the leftmost chain splits
    t3 = ORB.ORTree([1, 1, 0, 1, 0, 0, 0], [0.5, 0.25, 0, 0.125, 0, 0, 0], collect(1:8))
    @test predict(t3, [0.1]) == 1
    @test predict(t3, [0.2]) == 2
    @test predict(t3, [0.3]) == 4
    @test predict(t3, [0.7]) == 8
end

@testset "show" begin
    @test sprint(show, tr) == """
        x1 < 0.5
          x2 < 0.3
            → a
          x2 ≥ 0.3
            → b
        x1 ≥ 0.5
          → d
        """
    @test sprint(show, ORB.ORTree([0], [0.0], [:p, :q])) == "→ q\n"
    # thresholds rounded to 4 significant digits
    @test occursin("x1 < 0.3333", sprint(show, ORB.ORTree([1], [1 / 3], [:p, :q])))
end
