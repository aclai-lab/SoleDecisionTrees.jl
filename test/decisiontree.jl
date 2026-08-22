using Test

using SoleDecisionTrees
const SDT = SoleDecisionTrees

using SoleXplorer
const SX = SoleXplorer

using RDatasets
using DataFrames
using Random

using DecisionTree

rmse(ŷ, y) = sqrt(mean(abs2, ŷ .- y))
mae(ŷ, y)  = mean(abs, ŷ .- y)
r2(ŷ, y)   = 1 - sum(abs2, ŷ .- y) / sum(abs2, y .- mean(y))

# ---------------------------------------------------------------------------- #
#                                 iris test                                    #
# ---------------------------------------------------------------------------- #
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
X_train = SX.get_X(dt, :train)
X_train = Matrix(hcat(X_train...))
y_train = Vector(get_y(dt, :train)[1])
X_test = SX.get_X(dt, :test)
X_test = Matrix(hcat(X_test...))
y_test = Vector(get_y(dt, :test)[1])

d = SDT.DecisionTree(Classifier)
w = ones(Float32, length(y_train))
@btime SDT.fit(d, X_train, y_train; w, vnames);
# 23.436 μs (154 allocations: 12.47 KiB)
@btime DecisionTree.build_tree(y_train, X_train);
# 28.149 μs (131 allocations: 12.48 KiB)

d = SDT.DecisionTree(Classifier)
w = ones(Float32, length(y_train))
st = SDT.fit(d, X_train, y_train; w, vnames)
st_preds = SDT.apply(st, X_test)
st_accuracy = mean(st_preds .== y_test)
println("SoleTree accuracy: ", st_accuracy)

dt = DecisionTree.build_tree(y_train, X_train; rng=Xoshiro(42))
dt_preds = DecisionTree.apply_tree(dt, X_test)
dt_accuracy = mean(dt_preds .== y_test)
println("DecisionTree accuracy: ", dt_accuracy)

tot_st_accuracy = []
tot_rst_accuracy = []

for seed in 1:100
    local dt = SX.setup_dataset(
        X, y;
        model=SX.DecisionTreeClassifier(),
        vnames,
        rng=Xoshiro(seed)
    )
    local X_train = SX.get_X(dt, :train)
    local X_train = Matrix(hcat(X_train...))
    local y_train = Vector(get_y(dt, :train)[1])
    local X_test = SX.get_X(dt, :test)
    local X_test = Matrix(hcat(X_test...))
    local y_test = Vector(get_y(dt, :test)[1])

    local d = SDT.DecisionTree(Classifier)
    local w = ones(Float32, length(y_train))
    local st = SDT.fit(d, X_train, y_train; w, vnames)
    local st_preds = SDT.apply(st, X_test)
    local st_accuracy = mean(st_preds .== y_test)
    push!(tot_st_accuracy, st_accuracy)

    dt = build_tree(y_train, X_train; rng=Xoshiro(seed))
    local dt_preds = DecisionTree.apply_tree(dt, X_test)
    local dt_accuracy = mean(dt_preds .== y_test)

    @test sum(st_preds .!= dt_preds) ≤ 3
    @test isapprox(st_accuracy, dt_accuracy; atol=0.05)

    push!(tot_rst_accuracy, dt_accuracy)
end

println(
    "Mean accuracy — Sole: ", mean(tot_rst_accuracy),
    ", DT: ", mean(tot_st_accuracy),
)

# ---------------------------------------------------------------------------- #
#                                caravan test                                  #
# ---------------------------------------------------------------------------- #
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
X_train = SX.get_X(dt, :train)
X_train = Matrix(hcat(X_train...))
y_train = Vector(get_y(dt, :train)[1])
X_test = SX.get_X(dt, :test)
X_test = Matrix(hcat(X_test...))
y_test = Vector(get_y(dt, :test)[1])

d = SDT.DecisionTree(Classifier)
w = ones(Float32, length(y_train))
SDT.fit(d, X_train, y_train; w, vnames);
@btime SDT.fit(d, X_train, y_train; w, vnames);
# 41.076 ms (4605 allocations: 523.54 KiB)
@btime build_tree(y_train, X_train; rng=Xoshiro(11));
# # 41.872 ms (4915 allocations: 584.26 KiB)

d = SDT.DecisionTree(Classifier)
w = ones(Float32, length(y_train))
st = SDT.fit(d, X_train, y_train; w, vnames);
st_preds = SDT.apply(st, X_test)
st_accuracy = mean(st_preds .== y_test)
println("SoleTree accuracy: ", st_accuracy)

dt = DecisionTree.build_tree(y_train, X_train; rng=Xoshiro(42))
dt_preds = DecisionTree.apply_tree(dt, X_test)
dt_accuracy = mean(dt_preds .== y_test)
println("DecisionTree accuracy: ", dt_accuracy)

classnames, y_coded = SDT.assign(UInt32, y_train)
@test y_coded isa Vector{UInt32}
w = SDT.balance_weights(X_train, y_coded)
@test w isa Vector{Float32}

tot_st_accuracy = []
tot_rst_accuracy = []

for seed in 1:100
    local dt = SX.setup_dataset(
        X, y;
        model=SX.DecisionTreeClassifier(),
        vnames,
        rng=Xoshiro(seed)
    )
    local X_train = SX.get_X(dt, :train)
    local X_train = Matrix(hcat(X_train...))
    local y_train = Vector(get_y(dt, :train)[1])
    local X_test = SX.get_X(dt, :test)
    local X_test = Matrix(hcat(X_test...))
    local y_test = Vector(get_y(dt, :test)[1])

    local d = SDT.DecisionTree(Classifier)
    w = ones(Float32, length(y_train))
    local st = SDT.fit(d, X_train, y_train; w, vnames)
    local st_preds = SDT.apply(st, X_test)
    local st_accuracy = mean(st_preds .== y_test)
    push!(tot_st_accuracy, st_accuracy)

    local dt = build_tree(y_train, X_train; rng=Xoshiro(seed))
    local dt_preds = DecisionTree.apply_tree(dt, X_test)
    local dt_accuracy = mean(dt_preds .== y_test)

    @test sum(st_preds .!= dt_preds) ≤ 77
    @test isapprox(st_accuracy, dt_accuracy; atol=0.025)

    push!(tot_rst_accuracy, dt_accuracy)
end

println(
    "Mean accuracy — Sole: ", mean(tot_rst_accuracy),
    ", DT: ", mean(tot_st_accuracy),
)

# ---------------------------------------------------------------------------- #
#                                  pima test                                   #
# ---------------------------------------------------------------------------- #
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
X_train = SX.get_X(dt, :train)
X_train = Matrix(hcat(X_train...))
y_train = Vector(get_y(dt, :train)[1])
X_test = SX.get_X(dt, :test)
X_test = Matrix(hcat(X_test...))
y_test = Vector(get_y(dt, :test)[1])

d = SDT.DecisionTree(Classifier)
w = ones(Float32, length(y_train))
@btime SDT.fit(d, X_train, y_train; w, vnames);
# 171.191 μs (345 allocations: 33.90 KiB)
@btime build_tree(y_train, X_train; rng=Xoshiro(11));
# 153.694 μs (333 allocations: 22.56 KiB)

d = SDT.DecisionTree(Classifier)
w = ones(Float32, length(y_train))
st = SDT.fit(d, X_train, y_train; w, vnames);
st_preds = SDT.apply(st, X_test)
st_accuracy = mean(st_preds .== y_test)
println("SoleTree accuracy: ", st_accuracy)

dt = DecisionTree.build_tree(y_train, X_train; rng=Xoshiro(42))
dt_preds = DecisionTree.apply_tree(dt, X_test)
dt_accuracy = mean(dt_preds .== y_test)
println("DecisionTree accuracy: ", dt_accuracy)

tot_st_accuracy = []
tot_rst_accuracy = []

for seed in 1:100
    local dt = SX.setup_dataset(
        X, y;
        model=SX.DecisionTreeClassifier(),
        vnames,
        rng=Xoshiro(seed)
    )
    local X_train = SX.get_X(dt, :train)
    local X_train = Matrix(hcat(X_train...))
    local y_train = Vector(get_y(dt, :train)[1])
    local X_test = SX.get_X(dt, :test)
    local X_test = Matrix(hcat(X_test...))
    local y_test = Vector(get_y(dt, :test)[1])

    local d = SDT.DecisionTree(Classifier)
    local w = ones(Float32, length(y_train))
    local st = SDT.fit(d, X_train, y_train; w, vnames)
    local st_preds = SDT.apply(st, X_test)
    local st_accuracy = mean(st_preds .== y_test)
    push!(tot_st_accuracy, st_accuracy)

    local dt = build_tree(y_train, X_train; rng=Xoshiro(seed))
    local dt_preds = DecisionTree.apply_tree(dt, X_test)
    local dt_accuracy = mean(dt_preds .== y_test)

    @test sum(st_preds .!= dt_preds) ≤ 17
    @test isapprox(st_accuracy, dt_accuracy; atol=0.25)

    push!(tot_rst_accuracy, dt_accuracy)
end

println(
    "Mean accuracy — Sole: ", mean(tot_rst_accuracy),
    ", DT: ", mean(tot_st_accuracy),
)

# ---------------------------------------------------------------------------- #
#                                 boston test                                  #
# ---------------------------------------------------------------------------- #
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
X_train = SX.get_X(dt, :train)
X_train = Matrix(hcat(X_train...))
y_train = Vector(get_y(dt, :train)[1])
X_test = SX.get_X(dt, :test)
X_test = Matrix(hcat(X_test...))
y_test = Vector(get_y(dt, :test)[1])

d = SDT.DecisionTree(Regressor)
@btime SDT.fit(d, X_train, y_train; vnames);
# 638.855 μs (687 allocations: 50.07 KiB)
@btime build_tree(y_train, X_train; rng=Xoshiro(11));
# 632.191 μs (487 allocations: 42.73 KiB)

d = SDT.DecisionTree(Regressor)
st = SDT.fit(d, X_train, y_train; vnames);
st_preds = SDT.apply(st, X_test)
st_rmse = rmse(st_preds, y_test)
println("SoleTree accuracy: ", st_rmse)

dt = DecisionTree.build_tree(y_train, X_train; rng=Xoshiro(42))
dt_preds = DecisionTree.apply_tree(dt, X_test)
dt_rmse = rmse(dt_preds, y_test)
println("DecisionTree accuracy: ", dt_rmse)

tot_st_accuracy = []
tot_rst_accuracy = []

for seed in 1:100
    local dt = SX.setup_dataset(
        X, y;
        model=SX.DecisionTreeRegressor(),
        vnames,
        rng=Xoshiro(seed)
    )
    local X_train = SX.get_X(dt, :train)
    local X_train = Matrix(hcat(X_train...))
    local y_train = Vector(get_y(dt, :train)[1])
    local X_test = SX.get_X(dt, :test)
    local X_test = Matrix(hcat(X_test...))
    local y_test = Vector(get_y(dt, :test)[1])

    local d = SDT.DecisionTree(Regressor)
    local st = SDT.fit(d, X_train, y_train; vnames)
    local st_preds = SDT.apply(st, X_test)
    local st_accuracy = rmse(st_preds, y_test)
    push!(tot_st_accuracy, st_accuracy)

    local dt = build_tree(y_train, X_train; rng=Xoshiro(seed))
    local dt_preds = DecisionTree.apply_tree(dt, X_test)
    local dt_accuracy = rmse(dt_preds, y_test)

    @test isapprox(st_accuracy, dt_accuracy; atol=0.17)

    push!(tot_rst_accuracy, dt_accuracy)
end

println(
    "Mean accuracy — Sole: ", mean(tot_rst_accuracy),
    ", DT: ", mean(tot_st_accuracy),
)
