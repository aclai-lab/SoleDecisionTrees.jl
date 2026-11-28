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
