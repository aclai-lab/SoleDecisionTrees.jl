using Test
using SoleDecisionTrees
const SDT = SoleDecisionTrees

using BenchmarkTools
using RDatasets
using CategoricalArrays
using InteractiveUtils

iris_df = dataset("datasets", "iris")
y = iris_df.Species
Xdf = select(iris_df, Not(:Species))

X = Matrix{Float32}(Xdf)

for mf in (nothing, AllFeats, SqrtFeats, Log2Feats, ThirdFeats, FracFeats(0.24), NFeats(3))
    sdt = isnothing(mf) ?
        SDT.SoleDecisionTree(Classifier, Xdf, y) :
        SDT.SoleDecisionTree(Classifier, Xdf, y; max_features=mf)

    # apply: class indices into `classlabels`
    idxs = SDT.apply(sdt, X)
    @test length(idxs) == length(y)
    @test all(i -> 1 ≤ i ≤ length(sdt.graph.classlabels), idxs)

    # predict: class labels
    preds = sdt.graph.classlabels[idxs]
    @test length(preds) == length(y)
    @test preds ⊆ string.(levels(y))

    accuracy = sum(preds .== string.(y)) / length(y)
    println(rpad(isnothing(mf) ?
        "default" : string(mf), 20), " accuracy: ", round(accuracy; digits=4))
end

boston = dataset("MASS", "Boston")
yr = boston.MedV
Xr = select(boston, Not(:MedV))

X = Matrix{Float32}(Xr)

for mf in (nothing, AllFeats, SqrtFeats, Log2Feats, ThirdFeats, FracFeats(0.24), NFeats(3))
    sdt = isnothing(mf) ?
        SDT.SoleDecisionTree(Regressor, Xr, yr) :
        SDT.SoleDecisionTree(Regressor, Xr, yr; max_features=mf)

    # apply / predict: for regression `apply` already returns the predicted targets
    preds = SDT.apply(sdt, X)
    @test length(preds) == length(yr)
    @test all(isfinite, preds)

    # RMSE in the target's units, R² as the share of variance explained
    resid = preds .- yr
    rmse = sqrt(sum(abs2, resid) / length(yr))
    r2 = 1 - sum(abs2, resid) / sum(abs2, yr .- sum(yr) / length(yr))
    println(rpad(isnothing(mf) ? "default" : string(mf), 20),
        " rmse: ", round(rmse; digits=4), "  r2: ", round(r2; digits=4))
end
