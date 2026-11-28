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

using BenchmarkTools
using RDatasets
using DataFrames
using Random
using Printf
import DecisionTree as DT

# shuffled holdout split
function holdout(X, y; train_ratio=0.7, rng=Xoshiro(42))
    idxs = randperm(rng, length(y))
    ntrain = round(Int, train_ratio * length(y))
    tr, te = idxs[1:ntrain], idxs[ntrain+1:end]
    return X[tr, :], y[tr], X[te, :], y[te]
end

function load(name)
    df, target = if name == "Iris"
        dataset("datasets", "iris"), :Species
    elseif name == "Caravan"
        dataset("ISLR", "Caravan"), :Purchase
    elseif name == "Pima"
        dataset("MASS", "Pima.tr"), :Type
    elseif name == "Boston"
        dataset("MASS", "Boston"), :MedV
    end
    Xdf = select(df, Not(target))
    return Matrix{Float64}(Xdf), df[!, target]
end

ntreenodes(sdt) = SDT.Graphs.nv(sdt.graph.graph.graph)

const RESULTS = NamedTuple[]

function record!(name, task, F, nrows, nodes, b_sdt, b_dt, b_walk)
    push!(RESULTS, (;
        name, task, F, nrows, nodes,
        sdt_t=median(b_sdt).time, sdt_alloc=b_sdt.allocs, sdt_mem=b_sdt.memory,
        dt_t=median(b_dt).time, dt_alloc=b_dt.allocs, dt_mem=b_dt.memory,
        walk_t=median(b_walk).time,
    ))
end

# ---------------------------------------------------------------------------------------- #
#                                      classification                                      #
# ---------------------------------------------------------------------------------------- #
for name in ("Iris", "Caravan", "Pima"), F in (Float32, Float64)
    X, y = load(name)
    y = String.(y)
    X_train, y_train, X_test, _ = holdout(X, y)
    classlabels = sort(unique(y_train))

    d = SDT.DecisionTreeSetup(
        SDT.Classifier, SDT.Entropy;
        min_samples_leaf=1, min_samples_split=2, min_purity_increase=0.0,
        float_resolution=F
    )
    sdt = SDT.SoleDecisionTree(d, X_train, y_train; w=ones(F, length(classlabels)))
    dt = DT.build_tree(y_train, X_train, 0, 30, 1, 2, 0.0; rng=Xoshiro(42))

    # same eltype as the tree, so the comparison measures apply only
    Xq = F.(X_test)
    Xdt = X_test
    g = sdt.graph.graph
    row = @view Xq[1, :]

    b_sdt = @benchmark SDT.apply($sdt, $Xq)
    b_dt = @benchmark DT.apply_tree($dt, $Xdt)
    b_walk = @benchmark SDT.apply($g, 1, $row)

    record!(name, "class", F, size(Xq, 1), ntreenodes(sdt), b_sdt, b_dt, b_walk)
end

# ---------------------------------------------------------------------------------------- #
#                                        regression                                        #
# ---------------------------------------------------------------------------------------- #
for name in ("Boston",), F in (Float32, Float64)
    X, y = load(name)
    y = Float64.(y)
    X_train, y_train, X_test, _ = holdout(X, y)

    d = SDT.DecisionTreeSetup(
        SDT.Regressor;
        min_samples_leaf=5, min_samples_split=2, min_purity_increase=0.0,
        float_resolution=F
    )
    sdt = SDT.SoleDecisionTree(d, X_train, y_train)
    dt = DT.build_tree(y_train, X_train, 0, 30, 5, 2, 0.0; rng=Xoshiro(42))

    Xq = F.(X_test)
    Xdt = X_test
    g = sdt.graph.graph
    row = @view Xq[1, :]

    b_sdt = @benchmark SDT.apply($sdt, $Xq)
    b_dt = @benchmark DT.apply_tree($dt, $Xdt)
    b_walk = @benchmark SDT.apply($g, 1, $row)

    record!(name, "regr", F, size(Xq, 1), ntreenodes(sdt), b_sdt, b_dt, b_walk)
end

# ---------------------------------------------------------------------------------------- #
#                                          report                                          #
# ---------------------------------------------------------------------------------------- #
fmt_t(ns) = ns < 1e3 ? @sprintf("%.0f ns", ns) :
            ns < 1e6 ? @sprintf("%.1f μs", ns / 1e3) : @sprintf("%.2f ms", ns / 1e6)
fmt_mem(b) = b < 1024 ? "$b B" : b < 1024^2 ? @sprintf("%.1f KiB", b / 1024) :
             @sprintf("%.2f MiB", b / 1024^2)

println()
@printf("%-8s %-5s %-7s %5s %5s | %10s %8s %6s %10s | %10s %8s %6s %10s | %7s | %9s\n",
    "dataset", "task", "eltype", "rows", "nodes",
    "SDT", "ns/row", "allocs", "mem",
    "DT", "ns/row", "allocs", "mem",
    "DT/SDT", "1-row walk")
println("-"^150)
for r in RESULTS
    @printf("%-8s %-5s %-7s %5d %5d | %10s %8.1f %6d %10s | %10s %8.1f %6d %10s | %6.2fx | %9s\n",
        r.name, r.task, string(r.F), r.nrows, r.nodes,
        fmt_t(r.sdt_t), r.sdt_t / r.nrows, r.sdt_alloc, fmt_mem(r.sdt_mem),
        fmt_t(r.dt_t), r.dt_t / r.nrows, r.dt_alloc, fmt_mem(r.dt_mem),
        r.dt_t / r.sdt_t, fmt_t(r.walk_t))
end
println()
println("DT/SDT > 1 means SoleDecisionTrees is faster. Times are medians.")
