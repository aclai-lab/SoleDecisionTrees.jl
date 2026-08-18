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

config = DecisionTreeClassifier()

@test_nowarn fit(config, Matrix(Xdf), y; vnames=names(Xdf))
@test_nowarn fit(config, Matrix(Xdf), y)
@test_nowarn fit(config, Xdf, y; vnames=names(Xdf))
@test_nowarn fit(config, Xdf, y)
@test_nowarn fit(config, Matrix(Xdf), Vector(y))
@test_nowarn fit(config, Xdf, Vector(y); vnames=names(Xdf))
@test_nowarn fit(config, Xdf, Vector(y))

