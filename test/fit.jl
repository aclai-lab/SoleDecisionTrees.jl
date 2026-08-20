using Test
using SoleDecisionTrees
const SDT = SoleDecisionTrees

using RDatasets
using JET

iris_df = dataset("datasets", "iris")
y = iris_df.Species
Xdf = select(iris_df, Not(:Species))

boston = dataset("MASS", "Boston")
yr = boston.MedV
Xr = select(boston, Not(:MedV))

c_config = DecisionTree(Classifier)
r_config = DecisionTree(Regressor)

fit(c_config, Xdf, y)
fit(r_config, Xr, yr)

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
