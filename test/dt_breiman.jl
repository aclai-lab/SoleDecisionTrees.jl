# Does random forest select a subset of features for every tree or every node?

# That’s a good question, since the earlier random decision forests by Tin Kam Ho
# used the “random subspace method,” where each tree got a random subset of features.

# “Our method relies on an autonomous, pseudo-random procedure to select a small number
# of dimensions from a given feature space …”
# Ho, Tin Kam. “The random subspace method for constructing decision forests.”
# IEEE transactions on pattern analysis and machine intelligence 20.8 (1998): 832-844.

# However, a few years later, Leo Breiman described the procedure of selecting different
# subsets of features for each node (while a tree was given the full set of features)
# Leo Breiman’s formulation has become the “trademark” random forest algorithm that we
# typically refer to these days when we speak of “random forest”

# “… random forest with random features is formed by selecting at random, at each node,
# a small group of input variables to split on.”
# Breiman, Leo. “Random Forests” Machine learning 45.1 (2001): 5-32.

# To answer the question: Each tree gets the full set of features, but at each node,
# only a random subset of features is considered.

# ---------------------------------------------------------------------------------------- #
# This file checks Breiman's per-node sampling on single decision trees; rf_breiman.jl
# does the same on random forests. A SoleDecisionTree with `max_features` draws `mtry`
# features at every node; so does `DecisionTree.build_tree` with `n_subfeatures`.
# Both are fitted on every dataset of the test suite, with the same `mtry` and over
# several seeds, and compared on a fixed holdout split.
# ---------------------------------------------------------------------------------------- #
using Test
using SoleDecisionTrees
const SDT = SoleDecisionTrees

using DecisionTree
const DT = DecisionTree

using RDatasets
using DataFrames
using CategoricalArrays
using Random
using Printf
using BenchmarkTools

# ---------------------------------------------------------------------------------------- #
#                                         helpers                                          #
# ---------------------------------------------------------------------------------------- #
function br_holdout(X, y; train_ratio=0.7, rng=Xoshiro(42))
    idxs = randperm(rng, length(y))
    ntrain = round(Int, train_ratio * length(y))
    tr, te = idxs[1:ntrain], idxs[ntrain+1:end]
    return X[tr, :], y[tr], X[te, :], y[te]
end

# name => (dataframe, target, task)
datasets = [
    "Iris" => (() -> dataset("datasets", "iris"), :Species, Classifier),
    "Caravan" => (() -> dataset("ISLR", "Caravan"), :Purchase, Classifier),
    "Pima" => (() -> dataset("MASS", "Pima.tr"), :Type, Classifier),
    "Boston" => (() -> dataset("MASS", "Boston"), :MedV, Regressor),
    "mtcars" => (() -> select(dataset("datasets", "mtcars"), Not(:Model)), :MPG, Regressor),
    "trees" => (() -> dataset("datasets", "trees"), :Volume, Regressor),
]

function br_load(loader, target, task)
    df = loader()
    Xdf = select(df, Not(target))
    y = task === Classifier ? String.(df[!, target]) : Float64.(df[!, target])
    return Matrix{Float64}(Xdf), y, String.(names(Xdf))
end

rules = [SDT.AllFeats, Sqrt, Log2, Third]
seeds = 1:50
# DecisionTree.jl defaults, so the two trees grow under the same stopping rules
params = (; min_samples_leaf=1, min_samples_split=2, min_purity_increase=0.0)
# SoleDecisionTrees caps max_depth at 30, so DecisionTree.jl gets the same cap
max_depth = 30

br_mean(v) = sum(v) / length(v)
br_std(v) = (m = br_mean(v); sqrt(sum(abs2, v .- m) / max(length(v) - 1, 1)))
br_accuracy(p, y) = sum(p .== y) / length(y)
br_rmse(p, y) = sqrt(sum(abs2, p .- y) / length(y))

# features split on, and number of leaves, of a SoleDecisionTree:
# fadjlist[v] == [parent (self-loop for the root), left, right] for split nodes
function sdt_shape(sdt)
    g = sdt.graph
    feats, leaves = Set{Int}(), 0
    for v in 1:length(g.graph.fadjlist)
        if length(g.graph.fadjlist[v]) == 1
            leaves += 1
        else
            push!(feats, g[v].feature)
        end
    end
    return feats, leaves
end

# features split on, and number of leaves, of a DecisionTree.jl tree
dt_shape(t::DT.Root) = dt_shape!(Set{Int}(), t.node)
dt_shape!(s, ::DT.Leaf) = (s, 1)
function dt_shape!(s, n::DT.Node)
    push!(s, n.featid)
    _, l = dt_shape!(s, n.left)
    _, r = dt_shape!(s, n.right)
    return s, l + r
end

# one fit of each package with `mtry` features per node, from seed `seed`
function fit_pair(task, rule, mtry, seed, X, y, vnames, classlabels)
    if task === Classifier
        d = SDT.DecisionTreeSetup(
            Classifier, SDT.Entropy;
            max_depth, params..., max_features=rule, seed,
            float_resolution=Float64
        )
        sdt = SDT.SoleDecisionTree(
            d, X, y;
            w=ones(Float64, length(classlabels)),
            featurenames=vnames
        )
    else
        d = SDT.DecisionTreeSetup(
            Regressor, SDT.Anova;
            max_depth, params..., max_features=rule, seed,
            float_resolution=Float64
        )
        sdt = SDT.SoleDecisionTree(d, X, y; featurenames=vnames)
    end
    dt = DT.build_tree(
        y, X, mtry, max_depth,
        params.min_samples_leaf, params.min_samples_split,
        params.min_purity_increase;
        rng=Xoshiro(seed)
    )
    return sdt, dt
end

sdt_predict(::Type{Classifier}, sdt, X, classlabels) = classlabels[SDT.apply(sdt, X)]
sdt_predict(::Type{Regressor}, sdt, X, _) = SDT.apply(sdt, X)

Base.@kwdef mutable struct BrStats
    sdt_score::Vector{Float64} = Float64[]
    dt_score::Vector{Float64} = Float64[]
    sdt_leaves::Vector{Int} = Int[]
    dt_leaves::Vector{Int} = Int[]
    sdt_nfeats::Vector{Int} = Int[]   # distinct features a tree splits on
    dt_nfeats::Vector{Int} = Int[]
    sdt_preds::Vector{Any} = Any[]    # test predictions, one vector per seed
end

# ---------------------------------------------------------------------------------------- #
#                       SoleDecisionTree vs DecisionTree.jl, per node                      #
# ---------------------------------------------------------------------------------------- #
results = []

try
@testset "Breiman per-node sampling: SoleDecisionTree vs DecisionTree.jl" begin
    for (name, (loader, target, task)) in datasets
        X, y, vnames = br_load(loader, target, task)
        p = size(X, 2)
        classlabels = task === Classifier ? sort(unique(y)) : String[]
        X_train, y_train, X_test, y_test = br_holdout(X, y)
        score = task === Classifier ? br_accuracy : br_rmse

        for rule in rules
            mtry = clamp(SDT.max_feats(rule, p), 1, p)
            s = BrStats()

            @testset "$name / $(nameof(rule)) (mtry=$mtry of $p)" begin
                for seed in seeds
                    sdt, dt = fit_pair(
                        task, rule, mtry, seed, X_train, y_train, vnames, classlabels)

                    sp = sdt_predict(task, sdt, X_test, classlabels)
                    dp = DT.apply_tree(dt, X_test)
                    @test length(sp) == length(y_test)

                    sf, sl = sdt_shape(sdt)
                    df_, dl = dt_shape(dt)
                    push!(s.sdt_score, score(sp, y_test))
                    push!(s.dt_score, score(dp, y_test))
                    push!(s.sdt_leaves, sl)
                    push!(s.dt_leaves, dl)
                    push!(s.sdt_nfeats, length(sf))
                    push!(s.dt_nfeats, length(df_))
                    push!(s.sdt_preds, sp)
                end

                # every node visits its features in a random order, also with
                # `max_features=AllFeats` (where only tied splits depend on the order):
                # the seed alone decides the tree, so refitting with the same seed
                # must give the same tree
                sdt_again, _ = fit_pair(
                    task, rule, mtry, first(seeds), X_train, y_train, vnames, classlabels)
                @test sdt_predict(task, sdt_again, X_test, classlabels) ==
                    first(s.sdt_preds)

                if mtry < p
                    # the seed reaches the split search: trees differ across seeds
                    @test length(unique(s.sdt_preds)) > 1
                    # per node, not per tree: a Ho-style tree could never split on
                    # more than `mtry` features. a Breiman tree, given the whole
                    # feature set, does as soon as it has enough splits
                    @test maximum(s.sdt_nfeats) > mtry
                end

                # same algorithm, same mtry, ties broken at random by both: the two
                # packages must be equally good on average over the seeds (within
                # two standard errors of the gap, or 2 points of accuracy / 5% of
                # RMSE). with `AllFeats` the trees themselves are compared node by node
                # in loss.jl and regression.jl
                begin
                    gap = br_mean(s.sdt_score) - br_mean(s.dt_score)
                    se = sqrt(
                        (br_std(s.sdt_score)^2 + br_std(s.dt_score)^2) / length(seeds))
                    tol = max(2se, task === Classifier ? 0.02 : 0.05 * br_mean(s.dt_score))
                    @test abs(gap) ≤ tol
                    abs(gap) ≤ tol || @info "$name / $rule" gap tol
                end
            end

            push!(results, (; name, task, rule, mtry, p, s))
        end
    end
end
finally

# ---------------------------------------------------------------------------------------- #
#                                         report                                           #
# ---------------------------------------------------------------------------------------- #
println()
println("Single decision trees, per-node feature sampling, ",
    length(seeds), " seeds, 70/30 holdout")
println("score = test accuracy (classification) or test RMSE (regression), mean ± std")
println(rpad("dataset", 9), rpad("rule", 7), rpad("mtry", 8),
    rpad("SDT score", 18), rpad("DT score", 18),
    rpad("SDT leaves", 12), rpad("DT leaves", 12),
    rpad("SDT feats", 11), "DT feats")
for r in results
    s = r.s
    println(
        rpad(r.name, 9), rpad(string(nameof(r.rule)), 7), rpad("$(r.mtry)/$(r.p)", 8),
        rpad(@sprintf("%.4f ± %.4f", br_mean(s.sdt_score), br_std(s.sdt_score)), 18),
        rpad(@sprintf("%.4f ± %.4f", br_mean(s.dt_score), br_std(s.dt_score)), 18),
        rpad(@sprintf("%.1f", br_mean(s.sdt_leaves)), 12),
        rpad(@sprintf("%.1f", br_mean(s.dt_leaves)), 12),
        rpad(@sprintf("%.1f", br_mean(s.sdt_nfeats)), 11),
        @sprintf("%.1f", br_mean(s.dt_nfeats))
    )
end
end

# ---------------------------------------------------------------------------------------- #
#                         benchmark: speed, allocations and memory                         #
# ---------------------------------------------------------------------------------------- #
# The same fits as above, timed one package at a time with BenchmarkTools (the
# machinery behind `@btime`). For every dataset and rule:
# - fit:     SoleDecisionTree in Float64 (the precision DecisionTree.jl works in), in
#            Float32 (SoleDecisionTrees' default), and `DT.build_tree`
# - predict: the fitted trees applied to the test rows, labels included
# Each cell is the median time, the number of allocations and the memory allocated,
# over as many samples as fit in `bench_seconds`. Setups are built and data converted
# outside the timed call, so only the fit or the prediction is measured.
bench_seconds = 1.0
bench_seed = first(seeds)

function sdt_setup(task, rule, T)
    task === Classifier ?
        SDT.DecisionTreeSetup(
            Classifier, SDT.Entropy;
            max_depth, params..., max_features=rule, seed=bench_seed, float_resolution=T
        ) :
        SDT.DecisionTreeSetup(
            Regressor, SDT.Anova;
            max_depth, params..., max_features=rule, seed=bench_seed, float_resolution=T
        )
end

sdt_fit(::Type{Classifier}, d, X, y, w, vnames) =
    SDT.SoleDecisionTree(d, X, y; w, featurenames=vnames)
sdt_fit(::Type{Regressor}, d, X, y, _, vnames) =
    SDT.SoleDecisionTree(d, X, y; featurenames=vnames)

dt_fit(X, y, mtry) = DT.build_tree(
    y, X, mtry, max_depth,
    params.min_samples_leaf, params.min_samples_split, params.min_purity_increase;
    rng=Xoshiro(bench_seed)
)

# median time, allocations, memory of one benchmark
function bench(b)
    t = run(b; seconds=bench_seconds)
    m = median(t)
    return (; time=m.time, allocs=m.allocs, memory=m.memory)
end

fmt_time(ns) = ns < 1e3 ? @sprintf("%.0f ns", ns) :
    ns < 1e6 ? @sprintf("%.1f μs", ns / 1e3) :
    ns < 1e9 ? @sprintf("%.2f ms", ns / 1e6) : @sprintf("%.2f s", ns / 1e9)
fmt_mem(b) = b < 1024 ? "$b B" :
    b < 1024^2 ? @sprintf("%.1f KiB", b / 1024) : @sprintf("%.2f MiB", b / 1024^2)
fmt_cell(r) = rpad("$(fmt_time(r.time)) $(r.allocs) / $(fmt_mem(r.memory))", 30)

bench_results = []

for (name, (loader, target, task)) in datasets
    X, y, vnames = br_load(loader, target, task)
    p = size(X, 2)
    classlabels = task === Classifier ? sort(unique(y)) : String[]
    X_train, y_train, X_test, y_test = br_holdout(X, y)
    X_train32, X_test32 = Matrix{Float32}(X_train), Matrix{Float32}(X_test)
    y_train32 = task === Classifier ? y_train : Float32.(y_train)

    for rule in rules
        mtry = clamp(SDT.max_feats(rule, p), 1, p)
        d64, d32 = sdt_setup(task, rule, Float64), sdt_setup(task, rule, Float32)
        w64, w32 = ones(Float64, length(classlabels)), ones(Float32, length(classlabels))

        fit64 = bench(@benchmarkable sdt_fit(
            $task, $d64, $X_train, $y_train, $w64, $vnames))
        fit32 = bench(@benchmarkable sdt_fit(
            $task, $d32, $X_train32, $y_train32, $w32, $vnames))
        fitdt = bench(@benchmarkable dt_fit($X_train, $y_train, $mtry))

        sdt64 = sdt_fit(task, d64, X_train, y_train, w64, vnames)
        sdt32 = sdt_fit(task, d32, X_train32, y_train32, w32, vnames)
        dt = dt_fit(X_train, y_train, mtry)

        app64 = bench(@benchmarkable sdt_predict($task, $sdt64, $X_test, $classlabels))
        app32 = bench(@benchmarkable sdt_predict($task, $sdt32, $X_test32, $classlabels))
        appdt = bench(@benchmarkable DT.apply_tree($dt, $X_test))

        push!(bench_results,
            (; name, rule, mtry, p, fit64, fit32, fitdt, app64, app32, appdt))
    end
end

function print_bench(title, keys)
    println()
    println(title, "  (median time  allocations / memory)")
    println(rpad("dataset", 9), rpad("rule", 7), rpad("mtry", 8),
        rpad("SDT Float64", 30), rpad("SDT Float32", 30), rpad("DecisionTree.jl", 30),
        "DT time / SDT64 time")
    for r in bench_results
        a, b, c = (getfield(r, k) for k in keys)
        println(
            rpad(r.name, 9), rpad(string(nameof(r.rule)), 7), rpad("$(r.mtry)/$(r.p)", 8),
            fmt_cell(a), fmt_cell(b), fmt_cell(c),
            @sprintf("%.2fx", c.time / a.time)
        )
    end
end

print_bench("Fit, one tree on the training rows", (:fit64, :fit32, :fitdt))
print_bench("Predict, the test rows", (:app64, :app32, :appdt))
