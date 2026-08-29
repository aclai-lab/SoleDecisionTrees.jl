using Test
using SoleDecisionTrees
const SDT = SoleDecisionTrees

using BenchmarkTools
using RDatasets
using JET
using InteractiveUtils

iris_df = dataset("datasets", "iris")
y = iris_df.Species
Xdf = select(iris_df, Not(:Species))

boston = dataset("MASS", "Boston")
yr = boston.MedV
Xr = select(boston, Not(:MedV))

c_config = SDT.DecisionTreeConfig(Classifier)
# @code_warntype SDT.DecisionTreeConfig(Classifier)
# @btime SDT.DecisionTreeConfig(Classifier)
# 227.182 ns (9 allocations: 464 bytes)
# 212.735 ns (8 allocations: 416 bytes) no longer mutable
# 1.322 ns (0 allocations: 0 bytes) avoid to allocate rng
@test_nowarn SDT.DecisionTreeConfig(Classifier)

# ---------------------------------------------------------------------------- #
@code_warntype SDT.ClassificationBuffer{Classifier,UInt32,Float32}(0x00002710,0x000003e8);
@report_opt SDT.ClassificationBuffer{Classifier,UInt32,Float32}(0x00002710,0x000003e8);
@btime SDT.ClassificationBuffer{Classifier,UInt32,Float32}(0x00002710,0x000003e8);
# 386.605 ns (22 allocations: 168.62 KiB)

@code_warntype SDT.RegressionBuffer{Regressor,UInt32,Float32}(0x00002710);
@report_opt SDT.RegressionBuffer{Regressor,UInt32,Float32}(0x00002710);
@btime SDT.RegressionBuffer{Regressor,UInt32,Float32}(0x00002710);
# 206.858 ns (16 allocations: 156.69 KiB)
# 197.679 ns (13 allocations: 156.59 KiB) unused args undefined
