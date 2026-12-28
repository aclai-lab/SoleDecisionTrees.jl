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

# @btime SDT.SoleDecisionTree(Classifier, $Xc, $yc);
# 27.583 μs (176 allocations: 21.69 KiB)
# @btime SDT.SoleDecisionTree(Regressor, $Xr, $yr);
# 936.544 μs (328 allocations: 82.67 KiB)
# @btime SDT.SoleRandomForest(Classifier, $Xc, $yc);
# 140.568 μs (1833 allocations: 211.49 KiB)
# @btime SDT.SoleRandomForest(Regressor, $Xr, $yr);
# 3.110 ms (9007 allocations: 1.32 MiB)

ruleset_c_dt = SDT.listrules(c_dt)
ruleset_r_dt = SDT.listrules(r_dt)
ruleset_c_rf = SDT.listrules(c_rf)
ruleset_r_rf = SDT.listrules(r_rf)

@btime SDT.listrules($c_dt);
# 522.259 ns (35 allocations: 2.55 KiB)
@btime SDT.listrules($r_dt);
# 1.916 μs (110 allocations: 14.15 KiB)
@btime SDT.listrules($c_rf);
# 5.148 μs (417 allocations: 30.69 KiB)
@btime SDT.listrules($r_rf);
# 58.566 μs (3272 allocations: 404.59 KiB)

atoms_c_dt = SDT.atoms(ruleset_c_dt)
atoms_r_dt = SDT.atoms(ruleset_r_dt)
atoms_c_rf = SDT.atoms(ruleset_c_rf)
atoms_r_rf = SDT.atoms(ruleset_r_rf)

@btime SDT.atoms($ruleset_c_dt);
# 117.340 ns (12 allocations: 1.33 KiB)
@btime SDT.atoms($ruleset_r_dt);
# 9.639 μs (118 allocations: 123.69 KiB)
@btime SDT.atoms($ruleset_c_rf);
# 6.705 μs (259 allocations: 67.90 KiB)
@btime SDT.atoms($ruleset_r_rf);
# 661.884 μs (4194 allocations: 9.34 MiB)