using Test
using SoleDecisionTrees
const SDT = SoleDecisionTrees

using BenchmarkTools
using RDatasets
using CategoricalArrays
using JET
using InteractiveUtils

iris_df = dataset("datasets", "iris")
y = iris_df.Species
Xdf = select(iris_df, Not(:Species))

boston = dataset("MASS", "Boston")
yr = boston.MedV
Xr = select(boston, Not(:MedV))

c_config = SDT.DecisionTreeConfig(Classifier)
@test c_config isa SDT.DecisionTreeConfig{Classifier,UInt32,Float32,Entropy}
r_config = SDT.DecisionTreeConfig(Regressor)
@test r_config isa SDT.DecisionTreeConfig{Regressor,UInt32,Float32,Anova}

@test Xdf isa DataFrame
@test y isa CategoricalArray
@test_nowarn SDT.fit(c_config, Xdf, y)

X64 = Matrix{Float64}(Xdf)
ys = Vector{String}(y)
@test_nowarn SDT.fit(c_config, X64, ys)
@test_nowarn SDT.fit(c_config, X64, y)

X32 = Matrix{Float32}(Xdf)
@test_nowarn SDT.fit(c_config, X32, ys)
@test_nowarn SDT.fit(c_config, X32, y)

classlabels, yc = SDT.assign(UInt32, y)
@test_nowarn SDT.fit(c_config, Xdf, yc)
@test_nowarn SDT.fit(c_config, X64, yc)
# @test_nowarn SDT.fit(c_config, X32, yc, classlabels)

@test Xr isa DataFrame
@test yr isa Vector{Float64}
@test_nowarn SDT.fit(r_config, Xr, yr)

Xr64 = Matrix{Float64}(Xr)
@test_nowarn SDT.fit(r_config, Xr64, yr)

Xr32 = Matrix{Float32}(Xr)
@test_nowarn SDT.fit(r_config, Xr32, yr)

nobs, nfeats = SDT.check_data(X32, yc, names(Xdf))
@test nobs == 150
@test nfeats == 4

@code_warntype SDT.fit(c_config, Xdf, y);
@report_opt SDT.fit(c_config, Xdf, y);


@code_warntype SDT.fit(r_config, Xr, yr);
@report_opt SDT.fit(r_config, Xr, yr);
@btime SDT.fit(r_config, Xr, yr);
# 5.073 μs (44 allocations: 35.10 KiB)
# 5.398 μs (44 allocations: 27.41 KiB)
