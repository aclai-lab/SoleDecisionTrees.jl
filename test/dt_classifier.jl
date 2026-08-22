using Test

using SoleDecisionTrees
const SDT = SoleDecisionTrees

using SoleXplorer
const SX = SoleXplorer

using RDatasets
using DataFrames
using Random

using DecisionTree

# ---------------------------------------------------------------------------- #
#                                 iris test                                    #
# ---------------------------------------------------------------------------- #
iris_df = dataset("datasets", "iris")
y = String.(iris_df.Species)
Xdf = select(iris_df, Not(:Species))
X = Matrix(Xdf)
vnames = String.(names(Xdf))

dt = SX.setup_dataset(
    X,
    y;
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
# 27.952 μs (154 allocations: 12.84 KiB) original SoleTree
# 23.821 μs (156 allocations: 14.28 KiB)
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
    X,
    y;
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
# 44.983 ms (4606 allocations: 539.45 KiB) original SoleTree
# 40.034 ms (4608 allocations: 1.83 MiB)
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
    X,
    y;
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
# 164.283 μs (348 allocations: 37.86 KiB)
@btime build_tree(y_train, X_train; rng=Xoshiro(11));
# 280.488 μs (333 allocations: 22.56 KiB)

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

for seed in 1:300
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
