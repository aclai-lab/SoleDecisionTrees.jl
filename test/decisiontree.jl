using Test

using SoleDecisionTrees
const SDT = SoleDecisionTrees

using BenchmarkTools
using RDatasets
using DataFrames
using Random

using DecisionTree

rmse(ŷ, y) = sqrt(mean(abs2, ŷ .- y))
mae(ŷ, y) = mean(abs, ŷ .- y)
r2(ŷ, y) = 1 - sum(abs2, ŷ .- y) / sum(abs2, y .- mean(y))

# ---------------------------------------------------------------------------------------- #
#                                       iris test                                          #
# ---------------------------------------------------------------------------------------- #
iris_df = dataset("datasets", "iris")
y = String.(iris_df.Species)
Xdf = select(iris_df, Not(:Species))
X = Matrix(Xdf)
vnames = String.(names(Xdf))

dt = SX.setup_dataset(
    X, y;
    model=SX.DecisionTreeClassifier(),
    vnames,
    rng=Xoshiro(42)
)
classlabels = unique(y)
X_train = SX.get_X(dt, :train)
X_train = Matrix(hcat(X_train...))
y_train = Vector(get_y(dt, :train)[1])
X_test = SX.get_X(dt, :test)
X_test = Matrix(hcat(X_test...))
y_test = Vector(get_y(dt, :test)[1])

d = SDT.DecisionTreeSetup(
    SDT.Classifier;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)
w = ones(Float32, length(y_train))
@btime SDT.fit(d, X_train, y_train; w, vnames);
# 22.375 μs (116 allocations: 11.72 KiB)
@btime DecisionTree.build_tree(y_train, X_train);
# 26.005 μs (131 allocations: 11.81 KiB)

d = SDT.DecisionTreeSetup(
    SDT.Classifier;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)
w = rand(Xoshiro(42), Float32, length(y_train))
sdt = SDT.fit(d, X_train, y_train; w, vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("SoleTree accuracy: ", sdt_accuracy)

dt = DecisionTree.build_tree(y_train, X_train; rng=Xoshiro(42))
dt_preds = DecisionTree.apply_tree(dt, X_test)
dt_accuracy = mean(dt_preds .== y_test)
println("DecisionTree accuracy: ", dt_accuracy)

@btime SDT.apply(sdt, X_test)
# 1.048 μs (2 allocations: 240 bytes)
@btime DecisionTree.apply_tree(dt, X_test)
# 578.511 ns (92 allocations: 3.94 KiB)

tot_sdt_accuracy = []
tot_dt_accuracy = []

for seed in 1:100
    local dt = SX.setup_dataset(
        X, y;
        model=SX.DecisionTreeClassifier(),
        vnames,
        rng=Xoshiro(seed)
    )
    local classlabels = unique(y)
    local X_train = SX.get_X(dt, :train)
    local X_train = Matrix(hcat(X_train...))
    local y_train = Vector(get_y(dt, :train)[1])
    local X_test = SX.get_X(dt, :test)
    local X_test = Matrix(hcat(X_test...))
    local y_test = Vector(get_y(dt, :test)[1])

    local d = SDT.DecisionTreeSetup(
        SDT.Classifier;
        min_samples_leaf=1,
        min_samples_split=2,
        min_purity_increase=0.0
    )
    local w = ones(Float32, length(y_train))
    local sdt = SDT.fit(d, X_train, y_train; w, vnames)
    local sdt_preds = classlabels[SDT.apply(sdt, X_test)]
    local sdt_accuracy = mean(sdt_preds .== y_test)
    push!(tot_sdt_accuracy, sdt_accuracy)

    dt = build_tree(y_train, X_train; rng=Xoshiro(seed))
    local dt_preds = DecisionTree.apply_tree(dt, X_test)
    local dt_accuracy = mean(dt_preds .== y_test)

    @test sum(sdt_preds .!= dt_preds) ≤ 3
    @test isapprox(sdt_accuracy, dt_accuracy; atol=0.05)

    push!(tot_dt_accuracy, dt_accuracy)
end

println(
    "Mean accuracy — Sole: ", mean(tot_sdt_accuracy),
    ", DecisionTree: ", mean(tot_dt_accuracy),
)

# ---------------------------------------------------------------------------------------- #
#                                      caravan test                                        #
# ---------------------------------------------------------------------------------------- #
df = dataset("ISLR", "Caravan")
y = String.(df.Purchase)
Xdf = select(df, Not(:Purchase))
X = Matrix(Xdf)
vnames = String.(names(Xdf))

dt = SX.setup_dataset(
    X, y;
    model=SX.DecisionTreeClassifier(),
    vnames,
    rng=Xoshiro(42)
)
classlabels = unique(y)
X_train = SX.get_X(dt, :train)
X_train = Matrix(hcat(X_train...))
y_train = Vector(get_y(dt, :train)[1])
X_test = SX.get_X(dt, :test)
X_test = Matrix(hcat(X_test...))
y_test = Vector(get_y(dt, :test)[1])

d = SDT.DecisionTreeSetup(
    SDT.Classifier;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)
w = ones(Float32, length(y_train))
SDT.fit(d, X_train, y_train; w, vnames);
@btime SDT.fit(d, X_train, y_train; w, vnames);
# 41.666 ms (2965 allocations: 519.05 KiB)
@btime build_tree(y_train, X_train; rng=Xoshiro(11));
# # 41.872 ms (4915 allocations: 584.26 KiB)

d = SDT.DecisionTreeSetup(
    SDT.Classifier;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)
w = ones(Float32, length(y_train))
sdt = SDT.fit(d, X_train, y_train; w, vnames);
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("SoleTree accuracy: ", sdt_accuracy)

dt = DecisionTree.build_tree(y_train, X_train; rng=Xoshiro(42))
dt_preds = DecisionTree.apply_tree(dt, X_test)
dt_accuracy = mean(dt_preds .== y_test)
println("DecisionTree accuracy: ", dt_accuracy)

classlabels, y_coded = SDT.assign(UInt32, y_train)
@test y_coded isa Vector{UInt32}
w = SDT.balance_weights(eltype(X_train), y_coded)
@test w isa Vector{Float32}

@btime SDT.apply(sdt, X_test)
# 233.432 μs (3 allocations: 6.95 KiB)
@btime DecisionTree.apply_tree(dt, X_test)
# 156.311 μs (3497 allocations: 696.18 KiB)

tot_sdt_accuracy = []
tot_dt_accuracy = []

for seed in 1:100
    local dt = SX.setup_dataset(
        X, y;
        model=SX.DecisionTreeClassifier(),
        vnames,
        rng=Xoshiro(seed)
    )
    local classlabels = unique(y)
    local X_train = SX.get_X(dt, :train)
    local X_train = Matrix(hcat(X_train...))
    local y_train = Vector(get_y(dt, :train)[1])
    local X_test = SX.get_X(dt, :test)
    local X_test = Matrix(hcat(X_test...))
    local y_test = Vector(get_y(dt, :test)[1])

    local d = SDT.DecisionTreeSetup(
        SDT.Classifier;
        min_samples_leaf=1,
        min_samples_split=2,
        min_purity_increase=0.0
    )
    local w = ones(Float32, length(y_train))
    local sdt = SDT.fit(d, X_train, y_train; w, vnames)
    local sdt_preds = classlabels[SDT.apply(sdt, X_test)]
    local sdt_accuracy = mean(sdt_preds .== y_test)
    push!(tot_sdt_accuracy, sdt_accuracy)

    local dt = build_tree(y_train, X_train; rng=Xoshiro(seed))
    local dt_preds = DecisionTree.apply_tree(dt, X_test)
    local dt_accuracy = mean(dt_preds .== y_test)

    @test sum(sdt_preds .!= dt_preds) ≤ 77
    @test isapprox(sdt_accuracy, dt_accuracy; atol=0.025)

    push!(tot_dt_accuracy, dt_accuracy)
end

println(
    "Mean accuracy — Sole: ", mean(tot_sdt_accuracy),
    ", DecisionTree: ", mean(tot_dt_accuracy),
)

# ---------------------------------------------------------------------------------------- #
#                                        pima test                                         #
# ---------------------------------------------------------------------------------------- #
pima_df = dataset("MASS", "Pima.tr")
y = String.(pima_df.Type)
Xdf = select(pima_df, Not(:Type))
X = Matrix(Xdf)
vnames = String.(names(Xdf))

dt = SX.setup_dataset(
    X, y;
    model=SX.DecisionTreeClassifier(),
    vnames,
    rng=Xoshiro(42)
)
classlabels = unique(y)
X_train = SX.get_X(dt, :train)
X_train = Matrix(hcat(X_train...))
y_train = Vector(get_y(dt, :train)[1])
X_test = SX.get_X(dt, :test)
X_test = Matrix(hcat(X_test...))
y_test = Vector(get_y(dt, :test)[1])

d = SDT.DecisionTreeSetup(
    SDT.Classifier;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)
w = ones(Float32, length(y_train))
@btime SDT.fit(d, X_train, y_train; w, vnames);
# 173.643 μs (242 allocations: 33.59 KiB)
@btime build_tree(y_train, X_train; rng=Xoshiro(11));
# 153.694 μs (333 allocations: 22.56 KiB)

d = SDT.DecisionTreeSetup(
    SDT.Classifier;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)
w = ones(Float32, length(y_train))
sdt = SDT.fit(d, X_train, y_train; w, vnames);
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("SoleTree accuracy: ", sdt_accuracy)

dt = DecisionTree.build_tree(y_train, X_train; rng=Xoshiro(42))
dt_preds = DecisionTree.apply_tree(dt, X_test)
dt_accuracy = mean(dt_preds .== y_test)
println("DecisionTree accuracy: ", dt_accuracy)

@btime SDT.apply(sdt, X_test)
# 2.709 μs (2 allocations: 304 bytes)
@btime DecisionTree.apply_tree(dt, X_test)
# 1.087 μs (122 allocations: 6.19 KiB)

tot_sdt_accuracy = []
tot_dt_accuracy = []

for seed in 1:100
    local dt = SX.setup_dataset(
        X, y;
        model=SX.DecisionTreeClassifier(),
        vnames,
        rng=Xoshiro(seed)
    )
    local classlabels = unique(y)
    local X_train = SX.get_X(dt, :train)
    local X_train = Matrix(hcat(X_train...))
    local y_train = Vector(get_y(dt, :train)[1])
    local X_test = SX.get_X(dt, :test)
    local X_test = Matrix(hcat(X_test...))
    local y_test = Vector(get_y(dt, :test)[1])

    local d = SDT.DecisionTreeSetup(
        SDT.Classifier;
        min_samples_leaf=1,
        min_samples_split=2,
        min_purity_increase=0.0
    )
    local w = ones(Float32, length(y_train))
    local sdt = SDT.fit(d, X_train, y_train; w, vnames)
    local sdt_preds = classlabels[SDT.apply(sdt, X_test)]
    local sdt_accuracy = mean(sdt_preds .== y_test)
    push!(tot_sdt_accuracy, sdt_accuracy)

    local dt = build_tree(y_train, X_train; rng=Xoshiro(seed))
    local dt_preds = DecisionTree.apply_tree(dt, X_test)
    local dt_accuracy = mean(dt_preds .== y_test)

    @test sum(sdt_preds .!= dt_preds) ≤ 17
    @test isapprox(sdt_accuracy, dt_accuracy; atol=0.25)

    push!(tot_dt_accuracy, dt_accuracy)
end

println(
    "Mean accuracy — Sole: ", mean(tot_sdt_accuracy),
    ", DecisionTree: ", mean(tot_dt_accuracy),
)

# ---------------------------------------------------------------------------------------- #
#                                       boston test                                        #
# ---------------------------------------------------------------------------------------- #
boston = dataset("MASS", "Boston")
yr = boston.MedV
Xr = select(boston, Not(:MedV))
X = Matrix{Float32}(Xr)
y = Float32.(yr)
vnames = String.(names(Xr))

dt = SX.setup_dataset(
    X, y;
    model=SX.DecisionTreeRegressor(),
    vnames,
    rng=Xoshiro(42)
)
classlabels = unique(y)
X_train = SX.get_X(dt, :train)
X_train = Matrix(hcat(X_train...))
y_train = Vector(get_y(dt, :train)[1])
X_test = SX.get_X(dt, :test)
X_test = Matrix(hcat(X_test...))
y_test = Vector(get_y(dt, :test)[1])

d = SDT.DecisionTreeSetup(
    SDT.Regressor;
    min_samples_leaf=5,
    min_samples_split=2,
    min_purity_increase=0.0
)
@btime SDT.fit(d, X_train, y_train; vnames);
# 656.674 μs (454 allocations: 45.79 KiB)
@btime build_tree(y_train, X_train; rng=Xoshiro(11));
# 644.120 μs (487 allocations: 42.73 KiB)

d = SDT.DecisionTreeSetup(
    SDT.Regressor;
    min_samples_leaf=5,
    min_samples_split=2,
    min_purity_increase=0.0
)
sdt = SDT.fit(d, X_train, y_train; vnames);
sdt_preds = SDT.apply(sdt, X_test)
st_rmse = rmse(sdt_preds, y_test)
println("SoleTree accuracy: ", st_rmse)

dt = DecisionTree.build_tree(y_train, X_train; rng=Xoshiro(42))
dt_preds = DecisionTree.apply_tree(dt, X_test)
dt_rmse = rmse(dt_preds, y_test)
println("DecisionTree accuracy: ", dt_rmse)

@btime SDT.apply(sdt, X_test)
# 9.255 μs (2 allocations: 704 bytes)
@btime DecisionTree.apply_tree(dt, X_test)
# 3.266 μs (306 allocations: 17.31 KiB)

tot_sdt_accuracy = []
tot_dt_accuracy = []

for seed in 1:100
    local dt = SX.setup_dataset(
        X, y;
        model=SX.DecisionTreeRegressor(),
        vnames,
        rng=Xoshiro(seed)
    )
    local classlabels = unique(y)
    local X_train = SX.get_X(dt, :train)
    local X_train = Matrix(hcat(X_train...))
    local y_train = Vector(get_y(dt, :train)[1])
    local X_test = SX.get_X(dt, :test)
    local X_test = Matrix(hcat(X_test...))
    local y_test = Vector(get_y(dt, :test)[1])

    local d = SDT.DecisionTreeSetup(
        SDT.Regressor;
        min_samples_leaf=5,
        min_samples_split=2,
        min_purity_increase=0.0
    )
    local sdt = SDT.fit(d, X_train, y_train; vnames)
    local sdt_preds = SDT.apply(sdt, X_test)
    local sdt_accuracy = rmse(sdt_preds, y_test)
    push!(tot_sdt_accuracy, sdt_accuracy)

    local dt = build_tree(y_train, X_train; rng=Xoshiro(seed))
    local dt_preds = DecisionTree.apply_tree(dt, X_test)
    local dt_accuracy = rmse(dt_preds, y_test)

    @test isapprox(sdt_accuracy, dt_accuracy; atol=0.17)

    push!(tot_dt_accuracy, dt_accuracy)
end

println(
    "Mean accuracy — Sole: ", mean(tot_sdt_accuracy),
    ", DecisionTree: ", mean(tot_dt_accuracy),
)
