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

c_config = SDT.DecisionTreeSetup(Classifier)
# InteractiveUtils.@code_warntype SDT.DecisionTreeSetup(Classifier)
# @btime SDT.DecisionTreeSetup(Classifier)
# 227.182 ns (9 allocations: 464 bytes)
# 212.735 ns (8 allocations: 416 bytes) no longer mutable
# 1.322 ns (0 allocations: 0 bytes) avoid to allocate rng
@test_nowarn SDT.DecisionTreeSetup(Classifier)

# ---------------------------------------------------------------------------------------- #
InteractiveUtils.@code_warntype SDT.ClassificationBuffer{Entropy,UInt32,Float32}(0x00002710, 0x000003e8, 0x00000004);
make_cbuf(n, k, f) = SDT.ClassificationBuffer{Entropy,UInt32,Float32}(n, k, f)
@report_opt make_cbuf(0x00002710, 0x000003e8, 0x00000004)
@btime SDT.ClassificationBuffer{Entropy,UInt32,Float32}(0x00002710, 0x000003e8, 0x00000004);

InteractiveUtils.@code_warntype SDT.RegressionBuffer{Anova,UInt32,Float32}(0x00002710, 0x00000004);
make_rbuf(n, f) = SDT.RegressionBuffer{Anova,UInt32,Float32}(n, f)
@report_opt make_rbuf(0x00002710, 0x00000004)
@btime SDT.RegressionBuffer{Anova,UInt32,Float32}(0x00002710, 0x00000004);
# 206.858 ns (16 allocations: 156.69 KiB)
# 197.679 ns (13 allocations: 156.59 KiB) unused args undefined
