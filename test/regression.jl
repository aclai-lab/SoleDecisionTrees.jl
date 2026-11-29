using Test

using SoleDecisionTrees
const SDT = SoleDecisionTrees

using RDatasets
using DataFrames
using Random
import DecisionTree as DT

# ---------------------------------------------------------------------------------------- #
#                                         helpers                                          #
# ---------------------------------------------------------------------------------------- #
# shuffled holdout split
function reg_holdout(X, y; train_ratio=0.7, rng=Xoshiro(42))
    idxs = randperm(rng, length(y))
    ntrain = round(Int, train_ratio * length(y))
    tr, te = idxs[1:ntrain], idxs[ntrain+1:end]
    return X[tr, :], y[tr], X[te, :], y[te]
end

function reg_load(name)
    df, target = if name == "Boston"
        dataset("MASS", "Boston"), :MedV
    elseif name == "mtcars"
        select(dataset("datasets", "mtcars"), Not(:Model)), :MPG
    elseif name == "trees"
        dataset("datasets", "trees"), :Volume
    end
    Xdf = select(df, Not(target))
    return Matrix{Float64}(Xdf), Float64.(df[!, target]), String.(names(Xdf))
end

reg_mean(v) = sum(v) / length(v)
sse(y, rows) = isempty(rows) ? 0.0 : sum(abs2, view(y, rows) .- reg_mean(view(y, rows)))

# decrease in sum of squared errors bought by a split, computed from scratch so the
# reference is independent of both packages' running-sum implementations
function reg_splitgain(X, y, rows, feature, threshold)
    l = rows[X[rows, feature] .< threshold]
    r = rows[X[rows, feature] .≥ threshold]
    return sse(y, rows) - sse(y, l) - sse(y, r), l, r
end

# SoleDecisionTree graph navigation:
# fadjlist[v] == [parent (self-loop for the root), left, right] for split nodes
reg_isleaf(g, v) = length(g.graph.fadjlist[v]) == 1
reg_children(g, v) = (g.graph.fadjlist[v][2], g.graph.fadjlist[v][3])

Base.@kwdef mutable struct RegStats
    errors::Vector{String} = String[]
    leaves::Int = 0
    splits::Int = 0
    split_ties::Int = 0
end

# Walk a DecisionTree.jl regression tree and a SoleDecisionTree side by side and
# record any difference in `stats` that tie-breaking cannot explain.

# DecisionTree.jl visits features in a random order while SoleDecisionTrees visits
# them in index order, so two splits with the same gain can be resolved differently
# without either tree being wrong.
# - equal split, or a different split with the same partition: recurse
# - different split, same gain, different partition: both are optimal, stop here
# - leaves: both must predict the mean target of the samples that reach them
function compare_regtrees!(stats, dtn, g, v, X, y, rows)
    dt_leaf, sdt_leaf = dtn isa DT.Leaf, reg_isleaf(g, v)

    if dt_leaf && sdt_leaf
        stats.leaves += 1
        μ = reg_mean(view(y, rows))
        isapprox(dtn.majority, μ; rtol=1e-9, atol=1e-9) ||
            push!(stats.errors, "DT leaf $(dtn.majority) ≠ mean $μ")
        isapprox(g[v].outcome, μ; rtol=1e-9, atol=1e-9) ||
            push!(stats.errors, "SDT leaf $(g[v].outcome) ≠ mean $μ")
        return
    end

    if dt_leaf != sdt_leaf
        push!(stats.errors,
            "leaf/split mismatch at n=$(length(rows)) (DT leaf=$dt_leaf, " *
            "sse=$(sse(y, rows)))")
        return
    end

    stats.splits += 1
    dt_f, dt_t = dtn.featid, dtn.featval
    sdt_f, sdt_t = g[v].feature, g[v].threshold
    sdt_l, sdt_r = reg_children(g, v)

    if dt_f == sdt_f && isapprox(dt_t, sdt_t)
        l = rows[X[rows, dt_f] .< dt_t]
        r = rows[X[rows, dt_f] .≥ dt_t]
        compare_regtrees!(stats, dtn.left, g, sdt_l, X, y, l)
        compare_regtrees!(stats, dtn.right, g, sdt_r, X, y, r)
        return
    end

    dt_gain, dt_l, dt_r = reg_splitgain(X, y, rows, dt_f, dt_t)
    sdt_gain, s_l, _ = reg_splitgain(X, y, rows, sdt_f, sdt_t)

    if !isapprox(dt_gain, sdt_gain; rtol=1e-6)
        push!(stats.errors,
            "different split at n=$(length(rows)): " *
            "DT f=$dt_f<$dt_t ($dt_gain) vs SDT f=$sdt_f<$sdt_t ($sdt_gain)")
        return
    end

    stats.split_ties += 1
    if sort(dt_l) == sort(s_l)
        # tied features producing the same partition: subtrees must still agree
        compare_regtrees!(stats, dtn.left, g, sdt_l, X, y, dt_l)
        compare_regtrees!(stats, dtn.right, g, sdt_r, X, y, dt_r)
    end
    return
end

function compare_regtrees(dt, sdt, X, y)
    s = RegStats()
    compare_regtrees!(s, dt.node, sdt.graph.graph, 1, X, y, collect(eachindex(y)))
    return s
end

# ---------------------------------------------------------------------------------------- #
#                           settings, datasets and losses to test                          #
# ---------------------------------------------------------------------------------------- #
const REG_SETTINGS = [
    # DecisionTree.jl defaults
    ("DecisionTree", (; min_samples_leaf=1, min_samples_split=2, min_purity_increase=0.0)),
    # rpart defaults
    ("RPart", (; min_samples_leaf=5, min_samples_split=20, min_purity_increase=0.01)),
]

const REG_DATASETS = ["Boston", "mtcars", "trees"]

# SoleDecisionTrees caps max_depth at 30, so DecisionTree.jl gets the same cap
const REG_MAX_DEPTH = 30

# ---------------------------------------------------------------------------------------- #
#                     SoleDecisionTrees vs DecisionTree.jl: regression                     #
# ---------------------------------------------------------------------------------------- #
# DecisionTree.jl's regressor minimises the sum of squared errors, which is
# SoleDecisionTrees' Anova loss.
@testset "SoleDecisionTrees vs DecisionTree.jl (regression)" begin
    for name in REG_DATASETS
        X, y, vnames = reg_load(name)
        X_train, y_train, X_test, y_test = reg_holdout(X, y)

        for (setting, p) in REG_SETTINGS
            @testset "$name / $setting / Anova" begin
                dt = DT.build_tree(
                    y_train, X_train,
                    0,  # n_subfeatures: use all
                    REG_MAX_DEPTH,
                    p.min_samples_leaf,
                    p.min_samples_split,
                    p.min_purity_increase;
                    rng=Xoshiro(42)
                )

                # Float64 matches DecisionTree.jl (SoleDecisionTrees defaults to Float32)
                d = SDT.DecisionTreeSetup(
                    SDT.Regressor, SDT.Anova;
                    max_depth=REG_MAX_DEPTH,
                    p...,
                    float_resolution=Float64
                )
                sdt = SDT.SoleDecisionTree(d, X_train, y_train; vnames)

                s = compare_regtrees(dt, sdt, X_train, y_train)
                @test isempty(s.errors)
                isempty(s.errors) || foreach(e -> @info(e), s.errors)
                @test s.splits + s.leaves > 1

                # when no ties were broken differently, predictions are identical
                if s.split_ties == 0
                    @test SDT.apply(sdt, X_train) ≈ DT.apply_tree(dt, X_train)
                    @test SDT.apply(sdt, X_test) ≈ DT.apply_tree(dt, X_test)
                end
            end
        end
    end
end

# ---------------------------------------------------------------------------------------- #
#                                    input validation                                      #
# ---------------------------------------------------------------------------------------- #
@testset "check_data error messages" begin
    rng = Xoshiro(5)
    X = rand(rng, 50, 2)
    y = randn(rng, 50)
    for (L, msg) in (
        (SDT.Gamma, "Gamma requires strictly positive targets."),
        (SDT.Poisson, "Poisson requires non-negative targets."),
    )
        err = try
            SDT.SoleDecisionTree(SDT.DecisionTreeSetup(SDT.Regressor, L), X, y)
            nothing
        catch e
            e
        end
        @test err isa AssertionError
        @test err.msg == msg
    end
end

# ---------------------------------------------------------------------------------------- #
#                                   deviance references                                    #
# ---------------------------------------------------------------------------------------- #
# unit deviances written out from McCullagh & Nelder (1989), independent of the
# sufficient-statistic form the package uses; the node fit is the mean target
xlogy(x, y) = iszero(x) ? zero(x * y) : x * log(y)
poisson_dev(y) = (μ = reg_mean(y); 2 * sum(xlogy(t, t / μ) - (t - μ) for t in y))
function tweedie_dev(y, p)
    μ = reg_mean(y)
    unit(t) = 2 * (
        (t > 0 ? t^(2 - p) : 0.0) / ((1 - p) * (2 - p)) -
        (t > 0 ? t * μ^(1 - p) : 0.0) / (1 - p) + μ^(2 - p) / (2 - p)
    )
    return sum(unit, y)
end

gamma_dev(y) = (μ = reg_mean(y); 2 * sum(-log(t / μ) + (t - μ) / μ for t in y))

# the package sums the node's targets normalised to z = (y - shift) / s, with
# shift and s the `targetshift` and `targetscale` of the node mean, and reports
# risks multiplied by `riskscale`
function pkg_normalise(L, y)
    m = reg_mean(y)
    s = SDT.targetscale(L, m)
    return (y .- SDT.targetshift(L, m)) ./ s, SDT.riskscale(L, s)
end

# node risk of `y`, as computed by the package from its sufficient statistics
function pkg_noderisk(L, y)
    z, rscale = pkg_normalise(L, y)
    tssq = sum(t -> SDT.riskterm(L, t), z)
    return rscale * SDT.noderisk(L, sum(z), tssq, length(z))
end

# improvement of splitting `y` into its first `nl` targets and the rest, as computed
# by the package from the running sums the split search keeps
function pkg_gain(L, y, nl)
    z, rscale = pkg_normalise(L, y)
    lsum, rsum = sum(z[1:nl]), sum(z[(nl + 1):end])
    return rscale * SDT.splitscore(L, lsum, rsum, nl, length(z) - nl, lsum + rsum, length(z))
end

# ---------------------------------------------------------------------------------------- #
#                                         Poisson                                          #
# ---------------------------------------------------------------------------------------- #
@testset "Poisson deviance" begin
    rng = Xoshiro(6)
    y = Float64.(rand(rng, 0:6, 40))
    y[1:5] .= 0

    # node risk is the Poisson deviance about the node mean
    @test pkg_noderisk(SDT.Poisson, y) ≈ poisson_dev(y)
    @test pkg_noderisk(SDT.Poisson, zeros(4)) == 0

    # split score is the deviance the split removes, all-zero children included
    for nl in (5, 12, 33)
        @test pkg_gain(SDT.Poisson, y, nl) ≈
            poisson_dev(y) - poisson_dev(y[1:nl]) - poisson_dev(y[(nl + 1):end])
    end
    @test pkg_gain(SDT.Poisson, y, 5) > pkg_gain(SDT.Poisson, y, 4)

    # Tweedie tends to Poisson as p → 1
    nl = 12
    @test pkg_gain(SDT.Tweedie{1.0001}, y, nl) ≈ pkg_gain(SDT.Poisson, y, nl) rtol = 1e-3

    # a count target with a step in the first feature
    X = rand(rng, 400, 2)
    yc = Float64.(rand(rng, 0:3, 400)) .+ 5 .* (X[:, 1] .> 0.5)
    for T in (Float32, Float64)
        d = SDT.DecisionTreeSetup(SDT.Regressor, SDT.Poisson; max_depth=1, float_resolution=T)
        sdt = SDT.SoleDecisionTree(d, X, yc)
        root = sdt.graph.graph[1]
        @test root.feature == 1
        @test abs(root.threshold - 0.5) < 0.02
        @test SDT.apply(sdt, X) ≈ ifelse.(X[:, 1] .< root.threshold,
            reg_mean(yc[X[:, 1] .< root.threshold]),
            reg_mean(yc[X[:, 1] .≥ root.threshold])) rtol = 1e-5
    end
end

# ---------------------------------------------------------------------------------------- #
#                                         Tweedie                                          #
# ---------------------------------------------------------------------------------------- #
@testset "Tweedie deviance and all-zero children" begin
    rng = Xoshiro(7)
    y = [zeros(6); 1 .+ 3 .* rand(rng, 30)]

    for p in (1.2, 1.5, 1.8)
        L = SDT.Tweedie{p}
        @test pkg_noderisk(L, y) ≈ tweedie_dev(y, p)
        @test pkg_noderisk(L, zeros(5)) == 0

        # the split isolating the zeros is scored, and scored as the deviance it removes
        for nl in (3, 6, 20)
            gain = pkg_gain(L, y, nl)
            @test isfinite(gain)
            @test gain ≈ tweedie_dev(y, p) - tweedie_dev(y[1:nl], p) -
                tweedie_dev(y[(nl + 1):end], p)
        end
        @test pkg_gain(L, y, 6) > max(pkg_gain(L, y, 5), pkg_gain(L, y, 7))
    end
    # three zeros and five targets summing to 10: normalised by the mean 1.25, the
    # zeros are z = -1 each, so the all-zero child has lsum = -3
    @test isfinite(SDT.splitscore(SDT.Tweedie{1.5}, -3.0, 3.0, 3, 5, 0.0, 8))
    # a running sum that rounding leaves slightly below that is an all-zero child
    @test SDT.splitscore(SDT.Tweedie{1.5}, -3.0 - 1e-12, 3.0, 3, 5, 0.0, 8) ==
        SDT.splitscore(SDT.Tweedie{1.5}, -3.0, 3.0, 3, 5, 0.0, 8)

    # zero-inflated target: exactly zero below 0.5 in the first feature
    X = rand(rng, 400, 2)
    yz = ifelse.(X[:, 1] .< 0.5, 0.0, 1 .+ rand(rng, 400))
    for T in (Float32, Float64)
        d = SDT.DecisionTreeSetup(
            SDT.Regressor, SDT.Tweedie(1.5); max_depth=1, float_resolution=T
        )
        sdt = SDT.SoleDecisionTree(d, X, yz)
        root = sdt.graph.graph[1]
        @test root.feature == 1
        left = X[:, 1] .< root.threshold
        @test all(iszero, yz[left])
        @test all(>(0), yz[.!left])
    end
end

@testset "Tweedie power validation" begin
    # the boundary powers are the exact limit losses
    @test SDT.check_loss(SDT.Tweedie{0}, Float32) === SDT.Anova
    @test SDT.check_loss(SDT.Tweedie{1.0}, Float32) === SDT.Poisson
    @test SDT.check_loss(SDT.Tweedie{2}, Float64) === SDT.Gamma
    @test (@inferred SDT.check_loss(SDT.Tweedie{1}, Float32)) === SDT.Poisson
    @test (@inferred SDT.check_loss(SDT.Tweedie{1.5}, Float32)) === SDT.Tweedie{1.5f0}
    @test SDT.check_loss(SDT.Tweedie{3}, Float32) === SDT.Tweedie{3.0f0}
    @test SDT.DecisionTreeSetup(SDT.Regressor, SDT.Tweedie(1.0)) isa
        SDT.DecisionTreeSetup{SDT.Poisson,Float32}

    # no Tweedie distribution has 0 < P < 1; negative and non-finite powers are
    # not supported
    for p in (0.5, 0.999, -1.0, Inf, NaN)
        @test_throws ArgumentError SDT.DecisionTreeSetup(SDT.Regressor, SDT.Tweedie(p))
    end

    rng = Xoshiro(8)
    X = rand(rng, 400, 2)
    y = 1 .+ 5 .* (X[:, 1] .> 0.5) .+ rand(rng, 400)

    # P = 1 and P = 2 used to give a single-leaf tree without any error
    for p in (1.0, 2.0), T in (Float32, Float64)
        d = SDT.DecisionTreeSetup(SDT.Regressor, SDT.Tweedie(p); float_resolution=T)
        sdt = SDT.SoleDecisionTree(d, X, y)
        @test sdt.graph.graph[1].feature == 1
    end

    # for P > 2 the deviance of a zero target diverges
    y0 = copy(y)
    y0[1:10] .= 0
    d = SDT.DecisionTreeSetup(SDT.Regressor, SDT.Tweedie(3.0))
    @test SDT.SoleDecisionTree(d, X, y).graph.graph[1].feature == 1
    err = try
        SDT.SoleDecisionTree(d, X, y0)
        nothing
    catch e
        e
    end
    @test err isa AssertionError
    @test err.msg == "Tweedie with P > 2 requires strictly positive targets."
    # for 1 < P < 2 zeros are fine, negative targets are not
    d = SDT.DecisionTreeSetup(SDT.Regressor, SDT.Tweedie(1.5))
    @test SDT.SoleDecisionTree(d, X, y0) isa SDT.SoleDecisionTree
    @test_throws AssertionError SDT.SoleDecisionTree(d, X, y .- 3)
end

# ---------------------------------------------------------------------------------------- #
#                                   numerical precision                                    #
# ---------------------------------------------------------------------------------------- #
# a large mean and a small step: Σy² - (Σy)²/n cancels to zero in Float32, which
# used to make the root a leaf for both squared-error losses
@testset "Anova and FriedmanMSE on a large-mean target in Float32" begin
    rng = Xoshiro(4)
    X = rand(rng, 400, 1)
    y = 1e6 .+ 0.5 .* (X[:, 1] .> 0.5) .+ 0.05 .* randn(rng, 400)

    for L in (SDT.Anova, SDT.FriedmanMSE)
        trees = map((Float32, Float64)) do T
            d = SDT.DecisionTreeSetup(SDT.Regressor, L; float_resolution=T)
            SDT.SoleDecisionTree(d, X, y)
        end
        root32, root64 = (t.graph.graph[1] for t in trees)
        @test root32.feature == 1
        @test abs(root32.threshold - 0.5) < 0.01
        @test root32.threshold ≈ root64.threshold
        # node risk: sum of squared deviations about the mean
        @test root64.impurity ≈ sse(y, eachindex(y))
        @test root32.impurity ≈ sse(y, eachindex(y)) rtol = 0.05
        # leaves predict the mean of their samples
        @test SDT.apply(trees[1], X) ≈ SDT.apply(trees[2], X) rtol = 1e-6
    end
end

# the deviance losses are not shift-invariant, so they are not centred like the
# squared-error ones; their sums of raw targets (and of log y, y log y, y^(2-p))
# used to cancel in Float32 on a large mean with a small relative step, giving a
# wrong root split for Gamma and Poisson and a single leaf for Tweedie
@testset "deviance losses on a large-mean target in Float32" begin
    rng = Xoshiro(9)
    X = rand(rng, 400, 1)
    y = 1e6 .* (1 .+ 1e-4 .* (X[:, 1] .> 0.5) .+ 1e-5 .* rand(rng, 400))
    yb = big.(y)

    for (L, dev) in (
        (SDT.Gamma, gamma_dev),
        (SDT.Poisson, poisson_dev),
        (SDT.Tweedie{1.5}, v -> tweedie_dev(v, 1.5)),
    )
        trees = map((Float32, Float64)) do T
            d = SDT.DecisionTreeSetup(SDT.Regressor, L;
                float_resolution=T, max_depth=1, min_purity_increase=0.0)
            SDT.SoleDecisionTree(d, X, y)
        end
        root32, root64 = (t.graph.graph[1] for t in trees)
        @test root64.feature == 1
        @test abs(root64.threshold - 0.5) < 0.01
        @test root32.feature == root64.feature
        @test root32.threshold ≈ root64.threshold
        # node impurity is the deviance of the targets, in their own units
        @test root64.impurity ≈ dev(yb) rtol = 1e-6
        @test root32.impurity ≈ dev(yb) rtol = 1e-2
        @test SDT.apply(trees[1], X) ≈ SDT.apply(trees[2], X) rtol = 1e-6
    end
end

# the sums are normalised by the node mean, but the improvement compared with
# `min_purity_increase` stays in the units of the target's deviance
@testset "min_purity_increase in deviance units" begin
    rng = Xoshiro(10)
    X = rand(rng, 200, 1)
    y = 50 .* (1 .+ (X[:, 1] .> 0.5) .+ 0.2 .* rand(rng, 200))
    left = X[:, 1] .< 0.5

    for (L, dev) in (
        (SDT.Gamma, gamma_dev),
        (SDT.Poisson, poisson_dev),
        (SDT.Tweedie{1.5}, v -> tweedie_dev(v, 1.5)),
        (SDT.Anova, v -> sse(v, eachindex(v))),
    )
        gain = dev(y) - dev(y[left]) - dev(y[.!left])
        nnodes(mpi) = length(SDT.SoleDecisionTree(SDT.DecisionTreeSetup(
            SDT.Regressor, L; max_depth=1, min_purity_increase=mpi, float_resolution=Float64
        ), X, y).graph.graph.graph.fadjlist)
        @test nnodes(0.99 * gain / length(y)) == 3
        @test nnodes(1.01 * gain / length(y)) == 1
    end
end

# a loss defined outside the package gets the default normalisation: its raw
# targets, risks and scores reported as they are
struct RawSSE <: SDT.RegressionLoss end
SDT.riskterm(::Type{RawSSE}, y::T) where {T<:AbstractFloat} = y * y
SDT.noderisk(::Type{RawSSE}, tsum::T, tssq::T, n::Int) where {T<:AbstractFloat} =
    max(zero(T), tssq - tsum * tsum / n)
SDT.splitscore(::Type{RawSSE}, lsum::T, rsum::T, nl::Int, nr::Int, tsum::T, n::Int) where {T<:AbstractFloat} =
    lsum * lsum / nl + rsum * rsum / nr - tsum * tsum / n

@testset "custom regression loss" begin
    @test SDT.targetshift(RawSSE, 3.0) == 0
    @test SDT.targetscale(RawSSE, 3.0) == 1
    rng = Xoshiro(12)
    X = rand(rng, 300, 3)
    y = 2 .* X[:, 1] .+ X[:, 2] .^ 2 .+ 0.1 .* rand(rng, 300)
    for T in (Float32, Float64)
        trees = map((RawSSE, SDT.Anova)) do L
            d = SDT.DecisionTreeSetup(SDT.Regressor, L; max_depth=3, float_resolution=T)
            SDT.SoleDecisionTree(d, X, y)
        end
        @test SDT.apply(trees[1], X) ≈ SDT.apply(trees[2], X) rtol = 1e-5
        @test trees[1].graph.graph[1].impurity ≈ trees[2].graph.graph[1].impurity rtol = 1e-4
    end
end
