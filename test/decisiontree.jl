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
function dt_holdout(X, y, rng; train_ratio=0.7)
    idxs = randperm(rng, length(y))
    ntrain = round(Int, train_ratio * length(y))
    tr, te = idxs[1:ntrain], idxs[ntrain+1:end]
    return X[tr, :], y[tr], X[te, :], y[te]
end

dt_mean(v) = sum(v) / length(v)
dt_rmse(ŷ, y) = sqrt(dt_mean(abs2.(ŷ .- y)))
dt_accuracy(ŷ, y) = dt_mean(ŷ .== y)

function dt_load(name)
    df, target = if name == "Iris"
        dataset("datasets", "iris"), :Species
    elseif name == "Caravan"
        dataset("ISLR", "Caravan"), :Purchase
    elseif name == "Pima"
        dataset("MASS", "Pima.tr"), :Type
    elseif name == "Boston"
        dataset("MASS", "Boston"), :MedV
    end
    return Matrix{Float64}(select(df, Not(target))), df[!, target]
end

const NSEEDS = 100

# ---------------------------------------------------------------------------------------- #
#                                   input preparation                                      #
# ---------------------------------------------------------------------------------------- #
@testset "assign" begin
    classlabels, y_coded = SDT.assign(["b", "a", "c", "a", "b"])
    @test classlabels == ["a", "b", "c"]
    @test y_coded == [2, 1, 3, 1, 2]
    @test y_coded isa Vector{Int}
end

@testset "balance_weights" begin
    # class c has c samples, so every class has a different count
    for k in 2:10
        y = vcat([fill(c, c) for c in 1:k]...)
        w = SDT.balance_weights(Float64, y)

        @test length(w) == k
        # w[c] belongs to class c: every class carries the same total weight
        @test all(c -> w[c] * c ≈ length(y) / k, 1:k)
    end

    y = ["no", "no", "no", "yes"]
    w = SDT.balance_weights(Float32, y)
    @test w isa Vector{Float32}
    # labels are sorted by `assign`: "no" is class 1, "yes" class 2
    @test w ≈ Float32[2 / 3, 2]
end

# ---------------------------------------------------------------------------------------- #
#                       accuracy parity with DecisionTree.jl                               #
# ---------------------------------------------------------------------------------------- #
# loss.jl and regression.jl check, on one split, that both packages build the same
# tree up to tie-breaking. here the two are compared over many random holdout
# splits instead, on test-set predictions.

# DecisionTree.jl visits features in a random order and SoleDecisionTrees in index
# order, so tied splits can be resolved differently and the predictions of the two
# trees are not identical. the thresholds bound how far apart they may drift:
# - `max_mismatch`: fraction of test predictions that differ, on any single split
# - `mean_Δ`: mean over all splits of |accuracy difference| (rmse for regression)
# small datasets such as Pima leave more room for ties, hence the looser bounds.
const CLASSIFICATION_PARITY = [
    # name       max_mismatch  mean_Δ
    ("Iris",     0.10,         0.02),
    ("Caravan",  0.05,         0.01),
    ("Pima",     0.30,         0.05),
]

@testset "accuracy parity with DecisionTree.jl: $name" for (name, max_mismatch, mean_Δ) in
        CLASSIFICATION_PARITY
    X, y = dt_load(name)
    y = String.(y)
    classlabels = sort(unique(y))

    # DecisionTree.jl defaults; unit class weights and Float64 match DecisionTree.jl
    d = SDT.DecisionTreeSetup(
        SDT.Classifier, SDT.Entropy;
        min_samples_leaf=1,
        min_samples_split=2,
        min_purity_increase=0.0,
        float_resolution=Float64
    )
    w = ones(Float64, length(classlabels))

    mismatches = Float64[]
    Δaccuracy = Float64[]
    for seed in 1:NSEEDS
        X_train, y_train, X_test, y_test = dt_holdout(X, y, Xoshiro(seed))

        sdt = SDT.SoleDecisionTree(d, X_train, y_train; w)
        sdt_preds = classlabels[SDT.apply(sdt, X_test)]

        dt = DT.build_tree(
            y_train, X_train, 0, 30, 1, 2, 0.0;
            loss=DT.util.entropy,
            rng=Xoshiro(seed)
        )
        dt_preds = DT.apply_tree(dt, X_test)

        push!(mismatches, dt_mean(sdt_preds .!= dt_preds))
        push!(Δaccuracy, abs(dt_accuracy(sdt_preds, y_test) - dt_accuracy(dt_preds, y_test)))
    end

    @test maximum(mismatches) ≤ max_mismatch
    @test dt_mean(Δaccuracy) ≤ mean_Δ
end

@testset "rmse parity with DecisionTree.jl: Boston" begin
    X, y = dt_load("Boston")
    y = Float64.(y)

    # DecisionTree.jl regression defaults
    d = SDT.DecisionTreeSetup(
        SDT.Regressor, SDT.Anova;
        min_samples_leaf=5,
        min_samples_split=2,
        min_purity_increase=0.0,
        float_resolution=Float64
    )

    Δrmse = Float64[]
    for seed in 1:NSEEDS
        X_train, y_train, X_test, y_test = dt_holdout(X, y, Xoshiro(seed))

        sdt = SDT.SoleDecisionTree(d, X_train, y_train)
        dt = DT.build_tree(y_train, X_train, 0, 30, 5, 2, 0.0; rng=Xoshiro(seed))

        sdt_rmse = dt_rmse(SDT.apply(sdt, X_test), y_test)
        dt_rmse_ = dt_rmse(DT.apply_tree(dt, X_test), y_test)
        push!(Δrmse, abs(sdt_rmse - dt_rmse_) / dt_rmse_)
    end

    # relative rmse difference: at most 15% on any split, 2% on average
    @test maximum(Δrmse) ≤ 0.15
    @test dt_mean(Δrmse) ≤ 0.02
end
