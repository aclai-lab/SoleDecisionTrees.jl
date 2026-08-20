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
# @code_warntype DecisionTree(Classifier)
# @btime DecisionTree(Classifier)
# 227.182 ns (9 allocations: 464 bytes)
# 212.735 ns (8 allocations: 416 bytes) no longer mutable
# 1.322 ns (0 allocations: 0 bytes) avoid to allocate rng
@test_nowarn DecisionTree(Classifier)

# ---------------------------------------------------------------------------- #
c_config = DecisionTree(Classifier)
Xvalid = Float32.(Matrix(Xdf))
vnames = names(Xdf)
w = ones(Float32, length(y))
# @code_warntype SDT.TreeData(c_config, Xvalid, y);
# @report_opt SDT.TreeData(c_config, Xvalid, y);
# @btime SDT.TreeData(c_config, Xvalid, y);
# 5.324 μs (96 allocations: 8.90 KiB)
# 4.737 μs (93 allocations: 6.28 KiB)
# 4.881 μs (93 allocations: 6.30 KiB) added nobs and nfeats
@test_nowarn SDT.TreeData(c_config, Xvalid, y);

# @code_warntype SDT.TreeData(c_config, Xdf, y);
# @report_opt SDT.TreeData(c_config, Xdf, y);
# @btime SDT.TreeData(c_config, Xdf, y);
# 4.777 μs (73 allocations: 7.93 KiB)
# 4.738 μs (73 allocations: 7.95 KiB) added nobs and nfeats
@test_nowarn SDT.TreeData(c_config, Xdf, y);

X64 = Matrix(Xdf)
# @code_warntype SDT.TreeData(c_config, X64, y);
# @report_opt SDT.TreeData(c_config, X64, y);
# @btime SDT.TreeData(c_config, X64, y);
# 5.169 μs (98 allocations: 8.88 KiB)
# 4.878 μs (96 allocations: 8.77 KiB) removed types on struct declaration
# 5.029 μs (98 allocations: 9.99 KiB) added balance weight
# 4.961 μs (98 allocations: 10.01 KiB) added nobs and nfeats
@test_nowarn SDT.TreeData(c_config, X64, y);

# @code_warntype SDT.TreeData(c_config, Xvalid, y; vnames);
# @report_opt SDT.TreeData(c_config, Xvalid, y; vnames);
# @btime SDT.TreeData(c_config, Xvalid, y; vnames);
# 4.459 μs (65 allocations: 5.25 KiB)
# 4.443 μs (67 allocations: 5.89 KiB) added balance weight
# 4.471 μs (65 allocations: 5.25 KiB) removed types on assign func
# 4.412 μs (65 allocations: 5.22 KiB)
# 4.363 μs (65 allocations: 5.23 KiB) added nobs and nfeats
@test_nowarn SDT.TreeData(c_config, Xvalid, y; vnames);

# @code_warntype SDT.TreeData(c_config, X64, y; vnames);
# @report_opt SDT.TreeData(c_config, X64, y; vnames);
# @btime SDT.TreeData(c_config, X64, y; vnames);
# 4.545 μs (68 allocations: 7.71 KiB)
# 4.852 μs (70 allocations: 8.93 KiB) added balance weight
# 4.577 μs (70 allocations: 8.95 KiB) added nobs and nfeats
@test_nowarn SDT.TreeData(c_config, X64, y; vnames);

# @code_warntype SDT.TreeData(c_config, Xvalid, y; vnames);
# @report_opt SDT.TreeData(c_config, Xvalid, y; vnames);
# @btime SDT.TreeData(c_config, Xvalid, y; vnames);
# 5.009 μs (51 allocations: 4.88 KiB)
# 4.646 μs (65 allocations: 5.22 KiB) added balance weight
# 4.337 μs (65 allocations: 5.23 KiB) added nobs and nfeats
@test_nowarn SDT.TreeData(c_config, Xvalid, y; vnames);

# @code_warntype SDT.TreeData(c_config, Xvalid, y; w, vnames);
# @report_opt SDT.TreeData(c_config, Xvalid, y; w, vnames);
# @btime SDT.TreeData(c_config, Xvalid, y; w, vnames);
# 2.897 μs (61 allocations: 4.84 KiB)
# 2.943 μs (59 allocations: 4.05 KiB)
# 2.761 μs (59 allocations: 4.06 KiB) added nobs and nfeats
@test_nowarn SDT.TreeData(c_config, Xvalid, y; w, vnames);

# ---------------------------------------------------------------------------- #
r_config = DecisionTree(Regressor)

Xvalid = Float32.(Matrix(Xr))
vnames = names(Xr)
# @code_warntype SDT.TreeData(r_config, Xvalid, yr);
# @report_opt SDT.TreeData(r_config, Xvalid, yr);
# @btime SDT.TreeData(r_config, Xvalid, yr);
# 3.815 μs (97 allocations: 5.52 KiB)
# 3.815 μs (97 allocations: 5.54 KiB) added nobs and nfeats
@test_nowarn SDT.TreeData(r_config, Xvalid, yr);

# @code_warntype SDT.TreeData(r_config, Xr, yr);
# @report_opt SDT.TreeData(r_config, Xr, yr);
# @btime SDT.TreeData(r_config, Xr, yr);
# 4.975 μs (34 allocations: 28.81 KiB)
# 4.905 μs (34 allocations: 28.83 KiB) added nobs and nfeats
@test_nowarn SDT.TreeData(r_config, Xr, yr);

X64 = Matrix(Xr)
# @code_warntype SDT.TreeData(r_config, X64, yr);
# @report_opt SDT.TreeData(r_config, X64, yr);
# @btime SDT.TreeData(r_config, X64, yr);
# 5.691 μs (100 allocations: 31.36 KiB)
# 5.672 μs (100 allocations: 31.38 KiB) added nobs and nfeats
@test_nowarn SDT.TreeData(r_config, X64, yr);

# @code_warntype SDT.TreeData(r_config, Xvalid, yr; vnames);
# @report_opt SDT.TreeData(r_config, Xvalid, yr; vnames);
# @btime SDT.TreeData(r_config, Xvalid, yr; vnames);
# 2.896 μs (6 allocations: 2.15 KiB)
# 2.767 μs (6 allocations: 2.16 KiB) added nobs and nfeats
@test_nowarn SDT.TreeData(r_config, Xvalid, yr; vnames);

# @code_warntype SDT.TreeData(r_config, X64, yr; vnames);
# @report_opt SDT.TreeData(r_config, X64, yr; vnames);
# @btime SDT.TreeData(r_config, X64, yr; vnames);
# 4.587 μs (9 allocations: 27.98 KiB)
# 4.485 μs (9 allocations: 28.00 KiB) added nobs and nfeats
@test_nowarn SDT.TreeData(r_config, X64, yr; vnames);

# @code_warntype SDT.TreeData(r_config, Xvalid, yr; vnames);
# @report_opt SDT.TreeData(r_config, Xvalid, yr; vnames);
# @btime SDT.TreeData(r_config, Xvalid, yr; vnames);
# 2.910 μs (6 allocations: 2.15 KiB)
# 2.732 μs (6 allocations: 2.16 KiB) added nobs and nfeats
@test_nowarn SDT.TreeData(r_config, Xvalid, yr; vnames);

# ---------------------------------------------------------------------------- #
c_config = DecisionTree(Classifier)
X_check_weigth = Xdf[1:125,:]
y_check_weigth = y[1:125]
check_weigth = SDT.TreeData(c_config, X_check_weigth, y_check_weigth);
@test isapprox(check_weigth.w[1], 0.83333)
@test isapprox(check_weigth.w[51], 0.83333)
@test isapprox(check_weigth.w[101], 1.66666)

# ---------------------------------------------------------------------------- #
@code_warntype SDT.BufferState{Classifier,UInt32,Float32}(10000,1000);
@report_opt SDT.BufferState{Classifier,UInt32,Float32}(10000,1000);
@btime SDT.BufferState{Classifier,UInt32,Float32}(10000,1000);
# 386.605 ns (22 allocations: 168.62 KiB)

@code_warntype SDT.BufferState{Regressor,UInt32,Float32}(10000);
@report_opt SDT.BufferState{Regressor,UInt32,Float32}(10000);
@btime SDT.BufferState{Regressor,UInt32,Float32}(10000);
# 206.858 ns (16 allocations: 156.69 KiB)
# 197.679 ns (13 allocations: 156.59 KiB) unused args undefined
