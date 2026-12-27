using Test
using SoleDecisionTrees
const SDT = SoleDecisionTrees

using BenchmarkTools
using RDatasets
using CategoricalArrays
using InteractiveUtils

iris_df = dataset("datasets", "iris")
yc = iris_df.Species
Xdf = select(iris_df, Not(:Species))
Xc = Matrix(Xdf)

boston = dataset("MASS", "Boston")
yr = boston.MedV
Xr = select(boston, Not(:MedV))

c_dt = SDT.SoleDecisionTree(Classifier, Xc, yc)
r_dt = SDT.SoleDecisionTree(Regressor, Xr, yr)
c_rf = SDT.SoleRandomForest(Classifier, Xc, yc)
r_rf = SDT.SoleRandomForest(Regressor, Xr, yr)

classlabels = c_rf.classlabels
featurenames = c_rf.featurenames

@btime SDT.SoleDecisionTree(Classifier, $Xc, $yc);
# 49.172 μs (176 allocations: 22.78 KiB)
@btime SDT.SoleDecisionTree(Regressor, $Xr, $yr);
# 914.011 μs (328 allocations: 82.67 KiB)
@btime SDT.SoleRandomForest(Classifier, $Xc, $yc);
# 217.576 μs (1833 allocations: 212.48 KiB)
@btime SDT.SoleRandomForest(Regressor, $Xr, $yr);
# 4.856 ms (9007 allocations: 1.32 MiB)