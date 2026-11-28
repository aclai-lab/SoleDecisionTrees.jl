using Test
using SoleDecisionTrees
const SDT = SoleDecisionTrees

# ---------------------------------------------------------------------------------------- #
#                                        setup                                             #
# ---------------------------------------------------------------------------------------- #
# field values and defaults are covered in setup.jl; here only that building a
# setup is type stable and does not allocate.
@testset "DecisionTreeSetup construction" begin
    @test (@inferred SDT.DecisionTreeSetup(Classifier)) isa
        SDT.DecisionTreeSetup{Entropy,Float32}
    @test (@inferred SDT.DecisionTreeSetup(Regressor)) isa
        SDT.DecisionTreeSetup{Anova,Float32}

    SDT.DecisionTreeSetup(Classifier)  # compile first
    @test (@allocated SDT.DecisionTreeSetup(Classifier)) == 0
end

# ---------------------------------------------------------------------------------------- #
#                                       buffers                                            #
# ---------------------------------------------------------------------------------------- #
@testset "ClassificationBuffer" begin
    nobs, nclasses = 10_000, 4

    for (L, T) in ((Entropy, Float32), (Gini, Float64))
        b = @inferred SDT.ClassificationBuffer{L,T}(nobs, nclasses)

        @test b isa SDT.ClassificationBuffer{L,T}
        @test b.Xf isa Vector{T} && length(b.Xf) == nobs
        @test b.yf isa Vector{Int} && length(b.yf) == nobs
        @test b.idxs == 1:nobs
        for counts in (b.nc, b.ncl, b.ncr)
            @test counts isa Vector{T} && length(counts) == nclasses
        end

        # each field is its own array: the split search writes them independently
        @test !(b.nc === b.ncl || b.nc === b.ncr || b.ncl === b.ncr)
    end

    # the loss must be a classification loss
    @test_throws TypeError SDT.ClassificationBuffer{Anova,Float32}(nobs, nclasses)
end

@testset "RegressionBuffer" begin
    nobs = 10_000

    for (L, T) in ((Anova, Float32), (FriedmanMSE, Float64))
        b = @inferred SDT.RegressionBuffer{L,T}(nobs)

        @test b isa SDT.RegressionBuffer{L,T}
        @test b.Xf isa Vector{T} && length(b.Xf) == nobs
        @test b.yf isa Vector{T} && length(b.yf) == nobs
        @test b.idxs == 1:nobs
    end

    # the loss must be a regression loss
    @test_throws TypeError SDT.RegressionBuffer{Gini,Float32}(nobs)
end

# ---------------------------------------------------------------------------------------- #
#                                    tree nodes                                            #
# ---------------------------------------------------------------------------------------- #
@testset "BufferNode and fork" begin
    features = trues(5)
    root = SDT.BufferNode(0, 1:100, features)

    @test !ismutabletype(SDT.BufferNode)
    @test root.depth == 0
    @test root.region == 1:100
    @test root.features === features

    l, r = @inferred SDT.fork(root, 30)
    @test l.region == 1:30
    @test r.region == 31:100
    @test l.depth == r.depth == 1
    @test l.features === r.features === features

    # children of a non-root node stay inside the parent's region
    ll, lr = SDT.fork(l, 10)
    @test ll.region == 1:10
    @test lr.region == 11:30
    @test ll.depth == lr.depth == 2
    @test vcat(ll.region, lr.region, r.region) == root.region
end

@testset "Node" begin
    split = @inferred SDT.Node(3, 0.5f0, 2, 1.25f0)
    @test split isa SDT.Node{Float32}
    @test split.feature == 3
    @test split.threshold == 0.5f0
    @test split.depth == 2
    @test split.impurity == 1.25f0

    leaf = @inferred SDT.Node(2, 4, 0.0)
    @test leaf isa SDT.Node{Float64}
    @test leaf.feature == 0
    @test leaf.threshold == 0
    @test leaf.depth == 4
    @test leaf.impurity == 0.0
    @test leaf.outcome == 2.0
end
