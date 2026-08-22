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
SDT.fit(d, X_train, y_train; w=ones(length(y_train)), vnames);
@btime SDT.fit(d, X_train, y_train; w=ones(length(y_train)), vnames);
# 27.952 μs (154 allocations: 12.84 KiB) original SoleTree
# 29.118 μs (240 allocations: 19.58 KiB)
# @btime build_tree(y_train, X_train);
# 28.149 μs (131 allocations: 12.48 KiB)

d = SDT.DecisionTree(Classifier)
st = SDT.fit(d, X_train, y_train; w=ones(length(y_train)), vnames)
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
    local st = SDT.fit(d, X_train, y_train; w=ones(length(y_train)), vnames)
    local st_preds = SDT.apply(st, X_test)
    local st_accuracy = mean(st_preds .== y_test)
    push!(tot_st_accuracy, st_accuracy)

    dt = build_tree(y_train, X_train; rng=Xoshiro(seed))
    local dt_preds = DecisionTree.apply_tree(dt, X_test)
    local dt_accuracy = mean(dt_preds .== y_test)

    @test sum(st_preds .!= dt_preds) ≤ 3
    @test isapprox(st_accuracy, dt_accuracy; atol=0.06)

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
SDT.fit(d, X_train, y_train; vnames);
@btime SDT.fit(d, X_train, y_train; w=ones(length(y_train)), vnames);
# 44.983 ms (4606 allocations: 539.45 KiB) original SoleTree
# 41.312 ms (4931 allocations: 587.16 KiB)
# @btime build_tree(y_train, X_train; rng=Xoshiro(11));
# # 41.872 ms (4915 allocations: 584.26 KiB)

d = SDT.DecisionTree(Classifier)
st = SDT.fit(d, X_train, y_train; w=ones(length(y_train)), vnames);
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
    local st = SDT.fit(d, X_train, y_train; w=ones(length(y_train)), vnames)
    local st_preds = SDT.apply(st, X_test)
    local st_accuracy = mean(st_preds .== y_test)
    push!(tot_st_accuracy, st_accuracy)

    local dt = build_tree(y_train, X_train; rng=Xoshiro(seed))
    local dt_preds = DecisionTree.apply_tree(dt, X_test)
    local dt_accuracy = mean(dt_preds .== y_test)

    @test sum(st_preds .!= dt_preds) ≤ 181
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
@btime SDT.fit(d, X_train, y_train; w=ones(length(y_train)), vnames);
# 206.172 μs (345 allocations: 34.45 KiB) original SoleTree
# @btime build_tree(y_train, X_train; rng=Xoshiro(11));
# 280.488 μs (333 allocations: 22.56 KiB)

d = SDT.DecisionTree(Classifier)
st = SDT.fit(d, X_train, y_train; w=ones(length(y_train)), vnames);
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
    local st = SDT.fit(d, X_train, y_train; w=ones(length(y_train)), vnames)
    local st_preds = SDT.apply(st, X_test)
    local st_accuracy = mean(st_preds .== y_test)
    push!(tot_st_accuracy, st_accuracy)

    local dt = build_tree(y_train, X_train; rng=Xoshiro(seed))
    local dt_preds = DecisionTree.apply_tree(dt, X_test)
    local dt_accuracy = mean(dt_preds .== y_test)

    @test sum(st_preds .!= dt_preds) ≤ 29
    @test isapprox(st_accuracy, dt_accuracy; atol=0.25)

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
@btime SDT.fit($d, $X_train, $y_train; w=$w, vnames=$vnames);
# 166.777 μs (419 allocations: 39.68 KiB)
@btime DecisionTree.build_tree(y_train, X_train; rng=Xoshiro(11));
# 156.573 μs (333 allocations: 22.56 KiB)

d = SDT.DecisionTree(Classifier, Entropy)
st = SDT.fit(d, X_train, y_train; w=ones(length(y_train)), vnames);
st_preds = SDT.apply(st, X_test)
st_accuracy = mean(st_preds .== y_test)
println("SoleTree accuracy: ", st_accuracy)

dt = DecisionTree.build_tree(y_train, X_train; rng=Xoshiro(42))
dt_preds = DecisionTree.apply_tree(dt, X_test)
dt_accuracy = mean(dt_preds .== y_test)
println("DecisionTree accuracy: ", dt_accuracy)

dt2 = DecisionTree.build_tree(y_train, X_train; rng=Xoshiro(42))
dt_preds2 = DecisionTree.apply_tree(dt2, X_test)
dt_accuracy2 = mean(dt_preds2 .== y_test)
println("DecisionTree accuracy: ", dt_accuracy2)

@test dt_preds == dt_preds2
@test st_preds == dt_preds2
@test st_preds == dt_preds

@show dt_preds
@show dt_preds2
@show st_preds

node.node_impurity = 87.91182242358678
node.node_impurity = 28.016692205413527
node.node_impurity = 8.628261805577672
node.node_impurity = 4.979667096208342
node.node_impurity = 1.909542504884439
node.node_impurity = 0.0
node.node_impurity = 0.0
node.node_impurity = 0.0
node.node_impurity = 1.3862943611198906
node.node_impurity = 0.0
node.node_impurity = 0.0
node.node_impurity = 14.133576367146748
node.node_impurity = 0.0
node.node_impurity = 10.965027316423331
node.node_impurity = 6.445478801339061
node.node_impurity = 0.0
node.node_impurity = 4.7803567329033
node.node_impurity = 2.5020121176909393
node.node_impurity = 0.0
node.node_impurity = 0.0
node.node_impurity = 0.0
node.node_impurity = 2.5020121176909393
node.node_impurity = 0.0
node.node_impurity = 0.0
node.node_impurity = 41.28472830844703
node.node_impurity = -1.3322676295501878e-15
node.node_impurity = 35.45230279920359
node.node_impurity = 18.54796256812772
node.node_impurity = 12.5636613602904
node.node_impurity = 7.579101623243245
node.node_impurity = 2.5020121176909393
node.node_impurity = 0.0
node.node_impurity = 0.0
node.node_impurity = 2.703367253197828
node.node_impurity = 0.0
node.node_impurity = 0.0
node.node_impurity = 0.0
node.node_impurity = -1.3322676295501878e-15
node.node_impurity = 11.483256912075436
node.node_impurity = 8.698727571271512
node.node_impurity = -1.3322676295501878e-15
node.node_impurity = 6.18265418937591
node.node_impurity = 3.8190850097688767
node.node_impurity = 0.0
node.node_impurity = 0.0
node.node_impurity = 0.0
node.node_impurity = 0.0

nt = 140
nc = [45, 95]
nt = 79
nc = [9, 70]
nt = 56
nc = [2, 54]
nt = 54
nc = [1, 53]
nt = 3
nc = [1, 2]
nt = 2
nc = [0, 2]
nt = 1
nc = [1, 0]
nt = 51
nc = [0, 51]
nt = 2
nc = [1, 1]
nt = 1
nc = [1, 0]
nt = 1
nc = [0, 1]
nt = 23
nc = [7, 16]
nt = 7
nc = [0, 7]
nt = 16
nc = [7, 9]
nt = 11
nc = [3, 8]
nt = 4
nc = [0, 4]
nt = 7
nc = [3, 4]
nt = 5
nc = [1, 4]
nt = 1
nc = [1, 0]
nt = 4
nc = [0, 4]
nt = 2
nc = [2, 0]
nt = 5
nc = [4, 1]
nt = 1
nc = [0, 1]
nt = 4
nc = [4, 0]
nt = 61
nc = [36, 25]
nt = 6
nc = [0, 6]
nt = 55
nc = [36, 19]
nt = 27
nc = [12, 15]
nt = 21
nc = [6, 15]
nt = 11
nc = [6, 5]
nt = 5
nc = [1, 4]
nt = 1
nc = [1, 0]
nt = 4
nc = [0, 4]
nt = 6
nc = [5, 1]
nt = 5
nc = [5, 0]
nt = 1
nc = [0, 1]
nt = 10
nc = [0, 10]
nt = 6
nc = [6, 0]
nt = 28
nc = [24, 4]
nt = 15
nc = [11, 4]
nt = 6
nc = [6, 0]
nt = 9
nc = [5, 4]
nt = 6
nc = [2, 4]
nt = 4
nc = [0, 4]
nt = 2
nc = [2, 0]
nt = 3
nc = [3, 0]
nt = 13
nc = [13, 0]