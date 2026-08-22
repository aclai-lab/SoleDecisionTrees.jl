using Test
using SoleDecisionTrees
const SDT = SoleDecisionTrees

using RDatasets
using CategoricalArrays
using JET

iris_df = dataset("datasets", "iris")
y = iris_df.Species
Xdf = select(iris_df, Not(:Species))

boston = dataset("MASS", "Boston")
yr = boston.MedV
Xr = select(boston, Not(:MedV))

c_config = SDT.DecisionTree(Classifier)
@test c_config isa SDT.DecisionTree{Classifier,UInt32,Float32,Entropy}
r_config = DecisionTree(Regressor)
@test r_config isa SDT.DecisionTree{Regressor,UInt32,Float32,Anova}

@test Xdf isa DataFrame
@test y isa CategoricalArray
@test_nowarn fit(c_config, Xdf, y)

X64 = Matrix{Float64}(Xdf)
ys = Vector{String}(y)
@test_nowarn fit(c_config, X64, ys)
@test_nowarn fit(c_config, X64, y)

X32 = Matrix{Float32}(Xdf)
@test_nowarn fit(c_config, X32, ys)
@test_nowarn fit(c_config, X32, y)

yc = SDT.assign(UInt32, y)
@test_nowarn fit(c_config, Xdf, yc)
@test_nowarn fit(c_config, X64, yc)
@test_nowarn fit(c_config, X32, yc)

@test Xr isa DataFrame
@test yr isa Vector{Float64}
@test_nowarn fit(r_config, Xr, yr)

Xr64 = Matrix{Float64}(Xr)
@test_nowarn fit(r_config, Xr64, yr)

Xr32 = Matrix{Float32}(Xr)
@test_nowarn fit(r_config, Xr32, yr)

nobs, nfeats = SDT.check_data(X32, yc, names(Xdf))
@test nobs == 150
@test nfeats == 4





@code_warntype fit(c_config, Xdf, y);
@report_opt fit(c_config, Xdf, y);
@btime fit(c_config, Xdf, y);
# 5.292 μs (97 allocations: 11.27 KiB)
# 5.201 μs (101 allocations: 11.43 KiB) added root & stack

@code_warntype fit(r_config, Xr, yr);
@report_opt fit(r_config, Xr, yr);
@btime fit(r_config, Xr, yr);
# 5.073 μs (44 allocations: 35.10 KiB)
# 5.398 μs (44 allocations: 27.41 KiB)
