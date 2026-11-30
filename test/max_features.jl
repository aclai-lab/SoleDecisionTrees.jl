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

@test_nowarn SDT.SoleDecisionTree(Classifier, Xdf, y)
@test_nowarn SDT.SoleDecisionTree(Classifier, Xdf, y; max_features=AllFeats)
@test_nowarn SDT.SoleDecisionTree(Classifier, Xdf, y; max_features=SqrtFeats)
@test_nowarn SDT.SoleDecisionTree(Classifier, Xdf, y; max_features=Log2Feats)
@test_nowarn SDT.SoleDecisionTree(Classifier, Xdf, y; max_features=ThirdFeats)

@test_nowarn SDT.SoleDecisionTree(Classifier, Xdf, y; max_features=FracFeats(0.24))
@test_nowarn SDT.SoleDecisionTree(Classifier, Xdf, y; max_features=NFeats(3))
