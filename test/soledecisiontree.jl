using Test
using SoleDecisionTrees
const SDT = SoleDecisionTrees

using BenchmarkTools
using RDatasets
using CategoricalArrays
# using JET
using InteractiveUtils

iris_df = dataset("datasets", "iris")
y = iris_df.Species
Xdf = select(iris_df, Not(:Species))

boston = dataset("MASS", "Boston")
yr = boston.MedV
Xr = select(boston, Not(:MedV))

c_setup32 = SDT.DecisionTreeSetup(Classifier)
r_setup32 = SDT.DecisionTreeSetup(Regressor)
c_setup64 = SDT.DecisionTreeSetup(Classifier; float_resolution=Float64)
r_setup64 = SDT.DecisionTreeSetup(Regressor; float_resolution=Float64)

@test Xdf isa DataFrame
@test y isa CategoricalArray
@test_nowarn SDT.SoleDecisionTree(c_setup32, Xdf, y)

X64 = Matrix{Float64}(Xdf)
ys = Vector{String}(y)
@test_nowarn SDT.SoleDecisionTree(c_setup32, X64, ys)
@test_nowarn SDT.SoleDecisionTree(c_setup32, X64, y)
@test_nowarn SDT.SoleDecisionTree(c_setup64, X64, ys)
@test_nowarn SDT.SoleDecisionTree(c_setup64, X64, y)

X32 = Matrix{Float32}(Xdf)
@test_nowarn SDT.SoleDecisionTree(c_setup32, X32, ys)
@test_nowarn SDT.SoleDecisionTree(c_setup32, X32, y)
@test_nowarn SDT.SoleDecisionTree(c_setup64, X32, ys)
@test_nowarn SDT.SoleDecisionTree(c_setup64, X32, y)

classlabels, yc = SDT.assign(y)
@test_nowarn SDT.SoleDecisionTree(c_setup32, Xdf, yc)
@test_nowarn SDT.SoleDecisionTree(c_setup32, X64, yc)
# @test_nowarn SDT.SoleDecisionTree(c_setup32, X32, yc, classlabels)

@test Xr isa DataFrame
@test yr isa Vector{Float64}
@test_nowarn SDT.SoleDecisionTree(r_setup32, Xr, yr)

Xr64 = Matrix{Float64}(Xr)
@test_nowarn SDT.SoleDecisionTree(r_setup32, Xr64, yr)

Xr32 = Matrix{Float32}(Xr)
@test_nowarn SDT.SoleDecisionTree(r_setup32, Xr32, yr)

nobs, nfeats = SDT.check_data(Entropy, X32, yc, names(Xdf), string.(unique(yc)))
@test nobs == 150
@test nfeats == 4

InteractiveUtils.@code_warntype SDT.SoleDecisionTree(c_setup32, Xdf, y);
@report_opt SDT.SoleDecisionTree(c_setup32, Xdf, y);

InteractiveUtils.@code_warntype SDT.SoleDecisionTree(r_setup32, Xr, yr);
@report_opt SDT.SoleDecisionTree(r_setup32, Xr, yr);
@btime SDT.SoleDecisionTree(r_setup32, Xr, yr);

