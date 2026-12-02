using Test
using SoleDecisionTrees
const SDT = SoleDecisionTrees

using DecisionTree
const DT = DecisionTree

using BenchmarkTools
using RDatasets
using CategoricalArrays
using InteractiveUtils

iris_df = dataset("datasets", "iris")
y = iris_df.Species
Xdf = select(iris_df, Not(:Species))

boston = dataset("MASS", "Boston")
yr = boston.MedV
Xr = select(boston, Not(:MedV))

c_setup32 = SDT.RandomForestSetup(Classifier)
r_setup32 = SDT.RandomForestSetup(Regressor)
c_setup64 = SDT.RandomForestSetup(Classifier; float_resolution=Float64)
r_setup64 = SDT.RandomForestSetup(Regressor; float_resolution=Float64)

@test Xdf isa DataFrame
@test y isa CategoricalArray
@test_nowarn SDT.SoleRandomForest(c_setup32, Xdf, y)

X64 = Matrix{Float64}(Xdf)
ys = Vector{String}(y)
@test_nowarn SDT.SoleRandomForest(c_setup32, X64, ys)
@test_nowarn SDT.SoleRandomForest(c_setup32, X64, y)
@test_nowarn SDT.SoleRandomForest(c_setup64, X64, ys)
@test_nowarn SDT.SoleRandomForest(c_setup64, X64, y)

X32 = Matrix{Float32}(Xdf)
@test_nowarn SDT.SoleRandomForest(c_setup32, X32, ys)
@test_nowarn SDT.SoleRandomForest(c_setup32, X32, y)
@test_nowarn SDT.SoleRandomForest(c_setup64, X32, ys)
@test_nowarn SDT.SoleRandomForest(c_setup64, X32, y)

classlabels, yc = SDT.assign(y)
@test_nowarn SDT.SoleRandomForest(c_setup32, Xdf, yc)
@test_nowarn SDT.SoleRandomForest(c_setup32, X64, yc)
# @test_nowarn SDT.SoleRandomForest(c_setup32, X32, yc, classlabels)

@test Xr isa DataFrame
@test yr isa Vector{Float64}
@test_nowarn SDT.SoleRandomForest(r_setup32, Xr, yr)

Xr64 = Matrix{Float64}(Xr)
@test_nowarn SDT.SoleRandomForest(r_setup32, Xr64, yr)

Xr32 = Matrix{Float32}(Xr)
@test_nowarn SDT.SoleRandomForest(r_setup32, Xr32, yr)

nobs, nfeats = SDT.check_data(Entropy, X32, yc, names(Xdf), string.(unique(yc)))
@test nobs == 150
@test nfeats == 4

InteractiveUtils.@code_warntype SDT.SoleRandomForest(c_setup32, Xdf, y);
InteractiveUtils.@code_warntype SDT.SoleRandomForest(r_setup32, Xr, yr);

@btime SDT.SoleRandomForest(c_setup32, Xdf, y);
# 593.229 μs (6726 allocations: 1.06 MiB)

@btime DT.build_forest(y, Matrix(Xdf), -1, 100);
# 455.935 μs (25664 allocations: 2.35 MiB)

@btime SDT.SoleRandomForest(r_setup32, Xr, yr);
# 5.415 ms (28274 allocations: 2.37 MiB)

sdt = SDT.SoleRandomForest(c_setup32, Xdf, y);
dt = DT.build_forest(y, Matrix(Xdf), -1, 100);

# ---------------------------------------------------------------------------------------- #
mf = SDT.All
sdt = SDT.SoleRandomForest(Classifier, Xdf, y; ntrees=7, max_features=mf)
idxs = SDT.apply(sdt, X32)

for tree in sdt.forest
    feats = tree.featurenames
    println(feats)
    @test length(feats) === 4
end

mf = SDT.Sqrt
sdt = SDT.SoleRandomForest(Classifier, Xdf, y; ntrees=7, max_features=mf)
idxs = SDT.apply(sdt, X32)

for tree in sdt.forest
    feats = tree.featurenames
    println(feats)
    @test length(feats) === 2
end

mf = SDT.Log2
sdt = SDT.SoleRandomForest(Classifier, Xdf, y; ntrees=7, max_features=mf)
idxs = SDT.apply(sdt, X32)

for tree in sdt.forest
    feats = tree.featurenames
    println(feats)
    @test length(feats) === 2
end

mf = SDT.Third
sdt = SDT.SoleRandomForest(Classifier, Xdf, y; ntrees=7, max_features=mf)
idxs = SDT.apply(sdt, X32)

for tree in sdt.forest
    feats = tree.featurenames
    println(feats)
    @test length(feats) === 1
end

mf = SDT.Frac(0.24)
sdt = SDT.SoleRandomForest(Classifier, Xdf, y; ntrees=7, max_features=mf)
idxs = SDT.apply(sdt, X32)

for tree in sdt.forest
    feats = tree.featurenames
    println(feats)
    @test length(feats) === 0
end

mf = SDT.NFeats(3)
sdt = SDT.SoleRandomForest(Classifier, Xdf, y; ntrees=7, max_features=mf)
idxs = SDT.apply(sdt, X32)

for tree in sdt.forest
    feats = tree.featurenames
    println(feats)
    @test length(feats) === 3
end

# ---------------------------------------------------------------------------------------- #
mf = SDT.All
sdt = SDT.SoleRandomForest(Regressor, Xr, yr; ntrees=7, max_features=mf)
idxs = SDT.apply(sdt, Xr)

for tree in sdt.forest
    feats = tree.featurenames
    println(feats)
    @test length(feats) === 13
end

mf = SDT.Sqrt
sdt = SDT.SoleRandomForest(Regressor, Xr, yr; ntrees=7, max_features=mf)
idxs = SDT.apply(sdt, Xr)

for tree in sdt.forest
    feats = tree.featurenames
    println(feats)
    @test length(feats) === 3
end

mf = SDT.Log2
sdt = SDT.SoleRandomForest(Regressor, Xr, yr; ntrees=7, max_features=mf)
idxs = SDT.apply(sdt, Xr)

for tree in sdt.forest
    feats = tree.featurenames
    println(feats)
    @test length(feats) === 3
end

mf = SDT.Third
sdt = SDT.SoleRandomForest(Regressor, Xr, yr; ntrees=7, max_features=mf)
idxs = SDT.apply(sdt, Xr)

for tree in sdt.forest
    feats = tree.featurenames
    println(feats)
    @test length(feats) === 4
end

mf = SDT.Frac(0.24)
sdt = SDT.SoleRandomForest(Regressor, Xr, yr; ntrees=7, max_features=mf)
idxs = SDT.apply(sdt, Xr)

for tree in sdt.forest
    feats = tree.featurenames
    println(feats)
    @test length(feats) === 3
end

mf = SDT.NFeats(3)
sdt = SDT.SoleRandomForest(Regressor, Xr, yr; ntrees=7, max_features=mf)
idxs = SDT.apply(sdt, Xr)

for tree in sdt.forest
    feats = tree.featurenames
    println(feats)
    @test length(feats) === 3
end