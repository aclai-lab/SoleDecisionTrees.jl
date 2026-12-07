# Does random forest select a subset of features for every tree or every node?

# The earlier random decision forests by Tin Kam Ho used the "random subspace method",
# where each tree got a random subset of features.

# "Our method relies on an autonomous, pseudo-random procedure to select a small number
# of dimensions from a given feature space …"
# Ho, Tin Kam. "The random subspace method for constructing decision forests."
# IEEE transactions on pattern analysis and machine intelligence 20.8 (1998): 832-844.

# A few years later Leo Breiman described selecting a different subset of features at
# each node, while every tree is given the full set of features. Breiman's formulation
# is the one we mean today when we speak of "random forest".

# "… random forest with random features is formed by selecting at random, at each node,
# a small group of input variables to split on."
# Breiman, Leo. "Random Forests" Machine learning 45.1 (2001): 5-32.

# ---------------------------------------------------------------------------------------- #
# This file is the random forest counterpart of dt_breiman.jl. A SoleRandomForest with
# `max_features` grows every tree on a bootstrap sample of the rows and draws `mtry`
# features at every node; so does `DecisionTree.build_forest` with `n_subfeatures`.
# Both are fitted on every dataset of the test suite, with the same `mtry`, the same
# number of trees and the same bootstrap size, over several seeds, and compared on a
# fixed holdout split.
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
# a forest costs `ntrees` trees per fit: fewer seeds than for single trees
seeds = 1:10
ntrees = 20
# DecisionTree.jl's default bootstrap size; both packages draw with replacement
bootstrap = 0.7
# DecisionTree.jl defaults, so the trees grow under the same stopping rules
params = (; min_samples_leaf=1, min_samples_split=2, min_purity_increase=0.0)
# SoleDecisionTrees caps max_depth at 30, so DecisionTree.jl gets the same cap
max_depth = 30

br_mean(v) = sum(v) / length(v)
br_std(v) = (m = br_mean(v); sqrt(sum(abs2, v .- m) / max(length(v) - 1, 1)))
br_accuracy(p, y) = sum(p .== y) / length(y)
br_rmse(p, y) = sqrt(sum(abs2, p .- y) / length(y))

# features split on, and number of leaves, of one tree of a SoleRandomForest:
# fadjlist[v] == [parent (self-loop for the root), left, right] for split nodes
function sdt_shape(g)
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

# what identifies a tree: its shape and its splits. The leaves' outcome is left out,
# since split nodes leave it uninitialised
sdt_signature(g) =
    [(length(g.graph.fadjlist[v]), g[v].feature, g[v].threshold)
     for v in 1:length(g.graph.fadjlist)]

# features split on, and number of leaves, of one DecisionTree.jl tree. A forest
# keeps its trees as bare nodes, without the `Root` wrapper of `build_tree`
dt_shape(t::DT.Root) = dt_shape(t.node)
dt_shape(t::DT.LeafOrNode) = dt_shape!(Set{Int}(), t)
dt_shape!(s, ::DT.Leaf) = (s, 1)
function dt_shape!(s, n::DT.Node)
    push!(s, n.featid)
    _, l = dt_shape!(s, n.left)
    _, r = dt_shape!(s, n.right)
    return s, l + r
end

# per tree, averaged over the forest: distinct features split on and leaves. Also the
# largest number of distinct features any one tree splits on
function forest_shape(shapes)
    nfeats = [length(f) for (f, _) in shapes]
    leaves = [l for (_, l) in shapes]
    return br_mean(nfeats), maximum(nfeats), br_mean(leaves)
end
sdt_forest_shape(rf) = forest_shape(sdt_shape.(rf.forest))
dt_forest_shape(f) = forest_shape(dt_shape.(f.trees))

# class weights are left at 1 (`balance_weights=None`): DecisionTree.jl has none
function rf_setup(task, rule, seed, T; bootstrap=bootstrap)
    task === Classifier ?
        SDT.RandomForestSetup(
            Classifier, SDT.Entropy;
            max_depth, params..., ntrees, bootstrap, max_features=rule,
            balance_weights=None, seed, float_resolution=T
        ) :
        SDT.RandomForestSetup(
            Regressor, SDT.Anova;
            max_depth, params..., ntrees, bootstrap, max_features=rule,
            seed, float_resolution=T
        )
end

sdt_fit(d, X, y, vnames) = SDT.SoleRandomForest(d, X, y; featurenames=vnames)

dt_fit(X, y, mtry, seed) = DT.build_forest(
    y, X, mtry, ntrees, bootstrap, max_depth,
    params.min_samples_leaf, params.min_samples_split, params.min_purity_increase;
    rng=Xoshiro(seed)
)

# one fit of each package with `mtry` features per node, from seed `seed`
fit_pair(task, rule, mtry, seed, X, y, vnames) =
    sdt_fit(rf_setup(task, rule, seed, Float64), X, y, vnames), dt_fit(X, y, mtry, seed)

sdt_predict(::Type{Classifier}, rf, X) = rf.classlabels[SDT.apply(rf, X)]
sdt_predict(::Type{Regressor}, rf, X) = SDT.apply(rf, X)

Base.@kwdef mutable struct BrStats
    sdt_score::Vector{Float64} = Float64[]
    dt_score::Vector{Float64} = Float64[]
    sdt_leaves::Vector{Float64} = Float64[]   # mean leaves per tree
    dt_leaves::Vector{Float64} = Float64[]
    sdt_nfeats::Vector{Float64} = Float64[]   # mean distinct features per tree
    dt_nfeats::Vector{Float64} = Float64[]
    sdt_maxfeats::Vector{Int} = Int[]         # most distinct features of one tree
    sdt_preds::Vector{Any} = Any[]            # test predictions, one vector per seed
    sdt_trees::Vector{Any} = Any[]            # tree signatures of each forest, per seed
end

# ---------------------------------------------------------------------------------------- #
#                      SoleRandomForest vs DecisionTree.jl, per node                       #
# ---------------------------------------------------------------------------------------- #
results = []

try
@testset "Breiman per-node sampling: SoleRandomForest vs DecisionTree.jl" begin
    for (name, (loader, target, task)) in datasets
        X, y, vnames = br_load(loader, target, task)
        p = size(X, 2)
        X_train, y_train, X_test, y_test = br_holdout(X, y)
        score = task === Classifier ? br_accuracy : br_rmse

        for rule in rules
            mtry = clamp(SDT.max_feats(rule, p), 1, p)
            s = BrStats()

            @testset "$name / $(nameof(rule)) (mtry=$mtry of $p)" begin
                for seed in seeds
                    rf, dt = fit_pair(task, rule, mtry, seed, X_train, y_train, vnames)
                    @test length(rf.forest) == ntrees

                    sp = sdt_predict(task, rf, X_test)
                    dp = DT.apply_forest(dt, X_test)
                    @test length(sp) == length(y_test)

                    snf, smax, sl = sdt_forest_shape(rf)
                    dnf, _, dl = dt_forest_shape(dt)
                    push!(s.sdt_score, score(sp, y_test))
                    push!(s.dt_score, score(dp, y_test))
                    push!(s.sdt_leaves, sl)
                    push!(s.dt_leaves, dl)
                    push!(s.sdt_nfeats, snf)
                    push!(s.dt_nfeats, dnf)
                    push!(s.sdt_maxfeats, smax)
                    push!(s.sdt_preds, sp)
                    push!(s.sdt_trees, Set(sdt_signature.(rf.forest)))
                end

                # the seed alone decides the forest: refitting with the same seed
                # must give the same predictions
                rf_again = sdt_fit(
                    rf_setup(task, rule, first(seeds), Float64), X_train, y_train, vnames)
                @test sdt_predict(task, rf_again, X_test) == first(s.sdt_preds)

                # the seed reaches the bootstrap and the split search: forests differ
                # across seeds
                @test length(unique(s.sdt_preds)) > 1

                # forests of different seeds are independent draws, otherwise the
                # spread over the seeds, and the comparison below, mean nothing: two
                # consecutive seeds must not grow the same trees (DecisionTree.jl
                # derives each tree's generator from a number drawn from the seed)
                @test isempty(intersect(s.sdt_trees[1], s.sdt_trees[2]))

                if mtry < p
                    # per node, not per tree: a Ho-style tree could never split on
                    # more than `mtry` features. a Breiman tree, given the whole
                    # feature set, does as soon as it has enough splits
                    @test maximum(s.sdt_maxfeats) > mtry

                    # every tree draws its own features at every node: without the
                    # bootstrap (every tree sees all the rows) only the feature
                    # sampling can tell the trees of one forest apart, so they must
                    # not all be the same tree
                    rf_all_rows = sdt_fit(
                        rf_setup(task, rule, first(seeds), Float64; bootstrap=1.0),
                        X_train, y_train, vnames)
                    @test length(unique(sdt_signature.(rf_all_rows.forest))) > 1
                end

                # same algorithm, same mtry, same number of trees and bootstrap size:
                # the two packages must be equally good on average over the seeds
                # (within two standard errors of the gap, or 2 points of accuracy / 5%
                # of RMSE)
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
println("Random forests of ", ntrees, " trees, bootstrap ", bootstrap,
    ", per-node feature sampling, ", length(seeds), " seeds, 70/30 holdout")
println("score = test accuracy (classification) or test RMSE (regression), mean ± std")
println("leaves and feats = per tree, averaged over the forest and the seeds")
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
# - fit:     SoleRandomForest in Float64 (the precision DecisionTree.jl works in), in
#            Float32 (SoleDecisionTrees' default), and `DT.build_forest`
# - predict: the fitted forests applied to the test rows, labels included
# Both packages grow their trees on Julia threads, so the fit times depend on
# `Threads.nthreads()` (start Julia with `-t auto`). Each cell is the median time, the
# number of allocations and the memory allocated, over as many samples as fit in
# `bench_seconds`. Setups are built and data converted outside the timed call, so only
# the fit or the prediction is measured.
bench_seconds = 1.0
bench_seed = first(seeds)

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
fmt_cell(r) = rpad("$(fmt_time(r.time)) $(r.allocs) / $(fmt_mem(r.memory))", 32)

bench_results = []

for (name, (loader, target, task)) in datasets
    X, y, vnames = br_load(loader, target, task)
    p = size(X, 2)
    X_train, y_train, X_test, y_test = br_holdout(X, y)
    X_train32, X_test32 = Matrix{Float32}(X_train), Matrix{Float32}(X_test)
    y_train32 = task === Classifier ? y_train : Float32.(y_train)

    for rule in rules
        mtry = clamp(SDT.max_feats(rule, p), 1, p)
        d64 = rf_setup(task, rule, bench_seed, Float64)
        d32 = rf_setup(task, rule, bench_seed, Float32)

        fit64 = bench(@benchmarkable sdt_fit($d64, $X_train, $y_train, $vnames))
        fit32 = bench(@benchmarkable sdt_fit($d32, $X_train32, $y_train32, $vnames))
        fitdt = bench(@benchmarkable dt_fit($X_train, $y_train, $mtry, $bench_seed))

        rf64 = sdt_fit(d64, X_train, y_train, vnames)
        rf32 = sdt_fit(d32, X_train32, y_train32, vnames)
        dt = dt_fit(X_train, y_train, mtry, bench_seed)

        app64 = bench(@benchmarkable sdt_predict($task, $rf64, $X_test))
        app32 = bench(@benchmarkable sdt_predict($task, $rf32, $X_test32))
        appdt = bench(@benchmarkable DT.apply_forest($dt, $X_test))

        push!(bench_results,
            (; name, rule, mtry, p, fit64, fit32, fitdt, app64, app32, appdt))
    end
end

function print_bench(title, keys)
    println()
    println(title, "  (median time  allocations / memory)")
    println(rpad("dataset", 9), rpad("rule", 7), rpad("mtry", 8),
        rpad("SDT Float64", 32), rpad("SDT Float32", 32), rpad("DecisionTree.jl", 32),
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

println()
println("Threads: ", Threads.nthreads())
print_bench("Fit, one forest of $ntrees trees on the training rows", (:fit64, :fit32, :fitdt))
print_bench("Predict, the test rows", (:app64, :app32, :appdt))
