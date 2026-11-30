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

