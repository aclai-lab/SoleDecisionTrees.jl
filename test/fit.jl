using Test
using SoleDecisionTrees
const SDT = SoleDecisionTrees

using RDatasets

iris_df = dataset("datasets", "iris")
y = iris_df.Species
Xdf = select(iris_df, Not(:Species))

boston = dataset("MASS", "Boston")
yr = boston.MedV
Xr = select(boston, Not(:MedV))

c_config = DecisionTreeClassifier()

@test_nowarn fit(c_config, Matrix(Xdf), y; vnames=names(Xdf))
@test_nowarn fit(c_config, Matrix(Xdf), y)
@test_nowarn fit(c_config, Xdf, y; vnames=names(Xdf))
@test_nowarn fit(c_config, Xdf, y)
@test_nowarn fit(c_config, Matrix(Xdf), Vector(y))
@test_nowarn fit(c_config, Xdf, Vector(y); vnames=names(Xdf))
@test_nowarn fit(c_config, Xdf, Vector(y))

r_config = DecisionTreeRegressor()

@test_nowarn fit(r_config, Matrix(Xr), yr; vnames=names(Xr))
@test_nowarn fit(r_config, Matrix(Xr), yr)
@test_nowarn fit(r_config, Xr, yr; vnames=names(Xr))
@test_nowarn fit(r_config, Xr, yr)


