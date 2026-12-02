# ---------------------------------------------------------------------------------------- #
#                               benchmark: SDT.apply                                       #
# ---------------------------------------------------------------------------------------- #
# Standalone script, not part of runtests.jl. Run from the package root with:
#   julia --project=. test/benchmark_apply.jl
#
# Compares SoleDecisionTrees.apply against DecisionTree.apply_tree on the same
# data, for classification and regression, plus the single-row graph walk.

using SoleDecisionTrees
const SDT = SoleDecisionTrees

using DecisionTree
const DT = DecisionTree

using BenchmarkTools
using RDatasets
using DataFrames
using Printf
using Random

# shuffled holdout split
function holdout(X, y; train_ratio=0.7, rng=Xoshiro(42))
    idxs = randperm(rng, length(y))
    ntrain = round(Int, train_ratio * length(y))
    tr, te = idxs[1:ntrain], idxs[ntrain+1:end]
    return X[tr, :], y[tr], X[te, :], y[te]
end

load_df = Dict(
    "Iris" => (dataset("datasets", "iris"), :Species),
    "Caravan" => (dataset("ISLR", "Caravan"), :Purchase),
    "Pima" => (dataset("MASS", "Pima.tr"), :Type),
    "Boston" => (dataset("MASS", "Boston"), :MedV)
)

ntreenodes(sdt) = SDT.Graphs.nv(sdt.graph.graph.graph)

results = NamedTuple[]

function record!(name, task, T, nrows, nodes, b_sdt, b_dt, b_walk)
    push!(results, (;
        name, task, T, nrows, nodes,
        sdt_t=median(b_sdt).time, sdt_alloc=b_sdt.allocs, sdt_mem=b_sdt.memory,
        dt_t=median(b_dt).time, dt_alloc=b_dt.allocs, dt_mem=b_dt.memory,
        walk_t=median(b_walk).time,
    ))
end

# ---------------------------------------------------------------------------------------- #
#                                      classification                                      #
# ---------------------------------------------------------------------------------------- #
for name in ("Iris", "Caravan", "Pima"), T in (Float32, Float64)
    df, target = load_df[name]
    Xdf = select(df, Not(target))
    X = Matrix{Float64}(Xdf)
    y = df[!, target]
    X_train, y_train, X_test, _ = holdout(X, y)
    classlabels = sort(unique(y_train))

    d = SDT.DecisionTreeSetup(
        SDT.Classifier,
        SDT.Entropy;
        min_samples_leaf=1,
        min_samples_split=2,
        min_purity_increase=0.0,
        float_resolution=T
    )
    sdt = SDT.SoleDecisionTree(d, X_train, y_train; w=ones(T, length(classlabels)))
    dt = DT.build_tree(y_train, X_train, 0, 30, 1, 2, 0.0; rng=Xoshiro(42))

    # same eltype as the tree, so the comparison measures apply only
    Xq = T.(X_test)
    Xdt = X_test
    g = sdt.graph.graph
    row = @view Xq[1, :]

    b_sdt = @benchmark SDT.apply($sdt, $Xq)
    b_dt = @benchmark DT.apply_tree($dt, $Xdt)
    b_walk = @benchmark SDT.apply($g, 1, $row)

    record!(name, "class", T, size(Xq, 1), ntreenodes(sdt), b_sdt, b_dt, b_walk)
end

# ---------------------------------------------------------------------------------------- #
#                                        regression                                        #
# ---------------------------------------------------------------------------------------- #
for name in ("Boston",), T in (Float32, Float64)
    df, target = load_df[name]
    Xdf = select(df, Not(target))
    X = Matrix{Float64}(Xdf)
    y = Float64.(df[!, target])
    X_train, y_train, X_test, _ = holdout(X, y)

    d = SDT.DecisionTreeSetup(
        SDT.Regressor;
        min_samples_leaf=5,
        min_samples_split=2,
        min_purity_increase=0.0,
        float_resolution=T
    )
    sdt = SDT.SoleDecisionTree(d, X_train, y_train)
    dt = DT.build_tree(y_train, X_train, 0, 30, 5, 2, 0.0; rng=Xoshiro(42))

    Xq = T.(X_test)
    Xdt = X_test
    g = sdt.graph.graph
    row = @view Xq[1, :]

    b_sdt = @benchmark SDT.apply($sdt, $Xq)
    b_dt = @benchmark DT.apply_tree($dt, $Xdt)
    b_walk = @benchmark SDT.apply($g, 1, $row)

    record!(name, "regr", T, size(Xq, 1), ntreenodes(sdt), b_sdt, b_dt, b_walk)
end

# ---------------------------------------------------------------------------------------- #
#                                 random forest: settings                                  #
# ---------------------------------------------------------------------------------------- #
# Both forests get the same shape: same number of trees, same row subsample, same
# number of features tried at each split (round(√p), DecisionTree's default), so the
# trees have comparable sizes and the comparison measures apply only.
# DT.apply_forest runs single-threaded by default, like SDT.apply.
const NTREES = 20
const BOOTSTRAP = 0.7
const MAX_DEPTH = 30

nforestnodes(srf) = sum(tree -> SDT.Graphs.nv(tree.graph.graph), srf.forest)

rf_results = NamedTuple[]

function record_rf!(name, task, T, nrows, nodes, b_sdt, b_dt)
    push!(rf_results, (;
        name, task, T, nrows, nodes,
        sdt_t=median(b_sdt).time, sdt_alloc=b_sdt.allocs, sdt_mem=b_sdt.memory,
        dt_t=median(b_dt).time, dt_alloc=b_dt.allocs, dt_mem=b_dt.memory,
    ))
end

# ---------------------------------------------------------------------------------------- #
#                              random forest: classification                               #
# ---------------------------------------------------------------------------------------- #
for name in ("Iris", "Caravan", "Pima"), T in (Float32, Float64)
    df, target = load_df[name]
    Xdf = select(df, Not(target))
    X = Matrix{Float64}(Xdf)
    y = df[!, target]
    X_train, y_train, X_test, _ = holdout(X, y)
    k = round(Int, sqrt(size(X, 2)))

    s = SDT.RandomForestSetup(
        SDT.Classifier,
        SDT.Entropy;
        ntrees=NTREES,
        bootstrap=BOOTSTRAP,
        max_depth=MAX_DEPTH,
        max_features=SDT.NFeats(k),
        balance_weights=SDT.None,
        min_samples_leaf=1,
        min_samples_split=2,
        min_purity_increase=0.0,
        float_resolution=T
    )
    srf = SDT.SoleRandomForest(s, X_train, y_train)
    drf = DT.build_forest(y_train, X_train, k, NTREES, BOOTSTRAP, MAX_DEPTH, 1, 2, 0.0;
        rng=Xoshiro(42))

    Xq = T.(X_test)
    Xdt = X_test

    b_sdt = @benchmark SDT.apply($srf, $Xq)
    b_dt = @benchmark DT.apply_forest($drf, $Xdt)

    record_rf!(name, "class", T, size(Xq, 1), nforestnodes(srf), b_sdt, b_dt)
end

# ---------------------------------------------------------------------------------------- #
#                                random forest: regression                                 #
# ---------------------------------------------------------------------------------------- #
for name in ("Boston",), T in (Float32, Float64)
    df, target = load_df[name]
    Xdf = select(df, Not(target))
    X = Matrix{Float64}(Xdf)
    y = Float64.(df[!, target])
    X_train, y_train, X_test, _ = holdout(X, y)
    k = round(Int, sqrt(size(X, 2)))

    s = SDT.RandomForestSetup(
        SDT.Regressor;
        ntrees=NTREES,
        bootstrap=BOOTSTRAP,
        max_depth=MAX_DEPTH,
        max_features=SDT.NFeats(k),
        min_samples_leaf=5,
        min_samples_split=2,
        min_purity_increase=0.0,
        float_resolution=T
    )
    srf = SDT.SoleRandomForest(s, X_train, y_train)
    drf = DT.build_forest(y_train, X_train, k, NTREES, BOOTSTRAP, MAX_DEPTH, 5, 2, 0.0;
        rng=Xoshiro(42))

    Xq = T.(X_test)
    Xdt = X_test

    b_sdt = @benchmark SDT.apply($srf, $Xq)
    b_dt = @benchmark DT.apply_forest($drf, $Xdt)

    record_rf!(name, "regr", T, size(Xq, 1), nforestnodes(srf), b_sdt, b_dt)
end

# ---------------------------------------------------------------------------------------- #
#                                          report                                          #
# ---------------------------------------------------------------------------------------- #
fmt_t(ns) =
    ns < 1e3 ? @sprintf("%.0f ns", ns) :
    ns < 1e6 ? @sprintf("%.1f μs", ns / 1e3) :
    @sprintf("%.2f ms", ns / 1e6)

fmt_mem(b) =
    b < 1024 ? "$b B" :
    b < 1024^2 ? @sprintf("%.1f KiB", b / 1024) :
    @sprintf("%.2f MiB", b / 1024^2)

println("\ndecision tree")
@printf("%-8s %-5s %-7s %5s %5s | %10s %8s %6s %10s | %10s %8s %6s %10s | %7s | %9s\n",
    "dataset", "task", "eltype", "rows", "nodes",
    "SDT", "ns/row", "allocs", "mem",
    "DT", "ns/row", "allocs", "mem",
    "DT/SDT", "1-row walk")
println("-"^150)

for r in results
    @printf("%-8s %-5s %-7s %5d %5d | %10s %8.1f %6d %10s | %10s %8.1f %6d %10s | %6.2fx | %9s\n",
        r.name, r.task, string(r.T), r.nrows, r.nodes,
        fmt_t(r.sdt_t), r.sdt_t / r.nrows, r.sdt_alloc, fmt_mem(r.sdt_mem),
        fmt_t(r.dt_t), r.dt_t / r.nrows, r.dt_alloc, fmt_mem(r.dt_mem),
        r.dt_t / r.sdt_t, fmt_t(r.walk_t))
end

println("\nrandom forest ($NTREES trees, nodes summed over all trees)")
@printf("%-8s %-5s %-7s %5s %6s | %10s %8s %6s %10s | %10s %8s %6s %10s | %7s\n",
    "dataset", "task", "eltype", "rows", "nodes",
    "SDT", "ns/row", "allocs", "mem",
    "DT", "ns/row", "allocs", "mem",
    "DT/SDT")
println("-"^136)

for r in rf_results
    @printf("%-8s %-5s %-7s %5d %6d | %10s %8.1f %6d %10s | %10s %8.1f %6d %10s | %6.2fx\n",
        r.name, r.task, string(r.T), r.nrows, r.nodes,
        fmt_t(r.sdt_t), r.sdt_t / r.nrows, r.sdt_alloc, fmt_mem(r.sdt_mem),
        fmt_t(r.dt_t), r.dt_t / r.nrows, r.dt_alloc, fmt_mem(r.dt_mem),
        r.dt_t / r.sdt_t)
end
