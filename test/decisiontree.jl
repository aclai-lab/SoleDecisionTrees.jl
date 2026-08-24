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
mae(ŷ, y) = mean(abs, ŷ .- y)
r2(ŷ, y) = 1 - sum(abs2, ŷ .- y) / sum(abs2, y .- mean(y))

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

d = SDT.DecisionTree(
    SDT.Classifier;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)
w = ones(Float32, length(y_train))
@btime SDT.fit(d, X_train, y_train; w, vnames);
# 23.119 μs (156 allocations: 12.55 KiB)
@btime DecisionTree.build_tree(y_train, X_train);
# 28.149 μs (131 allocations: 12.48 KiB)

d = SDT.DecisionTree(
    SDT.Classifier;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)
w = ones(Float32, length(y_train))
sdt = SDT.fit(d, X_train, y_train; w, vnames)
sdt_preds = SDT.apply(sdt, X_test)
sdt_accuracy = mean(sdt_preds .== y_test)
println("SoleTree accuracy: ", sdt_accuracy)

dt = DecisionTree.build_tree(y_train, X_train; rng=Xoshiro(42))
dt_preds = DecisionTree.apply_tree(dt, X_test)
dt_accuracy = mean(dt_preds .== y_test)
println("DecisionTree accuracy: ", dt_accuracy)

@btime SDT.apply(sdt, X_test)
# 13.085 μs (2167 allocations: 68.83 KiB)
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
    local X_train = SX.get_X(dt, :train)
    local X_train = Matrix(hcat(X_train...))
    local y_train = Vector(get_y(dt, :train)[1])
    local X_test = SX.get_X(dt, :test)
    local X_test = Matrix(hcat(X_test...))
    local y_test = Vector(get_y(dt, :test)[1])

    local d = SDT.DecisionTree(
        SDT.Classifier;
        min_samples_leaf=1,
        min_samples_split=2,
        min_purity_increase=0.0
    )
    local w = ones(Float32, length(y_train))
    local sdt = SDT.fit(d, X_train, y_train; w, vnames)
    local sdt_preds = SDT.apply(sdt, X_test)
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

d = SDT.DecisionTree(
    SDT.Classifier;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)
w = ones(Float32, length(y_train))
SDT.fit(d, X_train, y_train; w, vnames);
@btime SDT.fit(d, X_train, y_train; w, vnames);
# 42.575 ms (4607 allocations: 523.62 KiB)
@btime build_tree(y_train, X_train; rng=Xoshiro(11));
# # 41.872 ms (4915 allocations: 584.26 KiB)

d = SDT.DecisionTree(
    SDT.Classifier;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)
w = ones(Float32, length(y_train))
sdt = SDT.fit(d, X_train, y_train; w, vnames);
sdt_preds = SDT.apply(sdt, X_test)
sdt_accuracy = mean(sdt_preds .== y_test)
println("SoleTree accuracy: ", sdt_accuracy)

dt = DecisionTree.build_tree(y_train, X_train; rng=Xoshiro(42))
dt_preds = DecisionTree.apply_tree(dt, X_test)
dt_accuracy = mean(dt_preds .== y_test)
println("DecisionTree accuracy: ", dt_accuracy)

classnames, y_coded = SDT.assign(UInt32, y_train)
@test y_coded isa Vector{UInt32}
w = SDT.balance_weights(X_train, y_coded)
@test w isa Vector{Float32}

@btime SDT.apply(sdt, X_test)
# 1.245 ms (274430 allocations: 8.79 MiB)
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
    local X_train = SX.get_X(dt, :train)
    local X_train = Matrix(hcat(X_train...))
    local y_train = Vector(get_y(dt, :train)[1])
    local X_test = SX.get_X(dt, :test)
    local X_test = Matrix(hcat(X_test...))
    local y_test = Vector(get_y(dt, :test)[1])

    local d = SDT.DecisionTree(
        SDT.Classifier;
        min_samples_leaf=1,
        min_samples_split=2,
        min_purity_increase=0.0
    )
    local w = ones(Float32, length(y_train))
    local sdt = SDT.fit(d, X_train, y_train; w, vnames)
    local sdt_preds = SDT.apply(sdt, X_test)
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

d = SDT.DecisionTree(
    SDT.Classifier;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)
w = ones(Float32, length(y_train))
@btime SDT.fit(d, X_train, y_train; w, vnames);
# 175.614 μs (347 allocations: 33.98 KiB)
@btime build_tree(y_train, X_train; rng=Xoshiro(11));
# 153.694 μs (333 allocations: 22.56 KiB)

d = SDT.DecisionTree(
    SDT.Classifier;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)
w = ones(Float32, length(y_train))
sdt = SDT.fit(d, X_train, y_train; w, vnames);
sdt_preds = SDT.apply(sdt, X_test)
sdt_accuracy = mean(sdt_preds .== y_test)
println("SoleTree accuracy: ", sdt_accuracy)

dt = DecisionTree.build_tree(y_train, X_train; rng=Xoshiro(42))
dt_preds = DecisionTree.apply_tree(dt, X_test)
dt_accuracy = mean(dt_preds .== y_test)
println("DecisionTree accuracy: ", dt_accuracy)

@btime SDT.apply(sdt, X_test)
# 36.665 μs (4784 allocations: 151.22 KiB)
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
    local X_train = SX.get_X(dt, :train)
    local X_train = Matrix(hcat(X_train...))
    local y_train = Vector(get_y(dt, :train)[1])
    local X_test = SX.get_X(dt, :test)
    local X_test = Matrix(hcat(X_test...))
    local y_test = Vector(get_y(dt, :test)[1])

    local d = SDT.DecisionTree(
        SDT.Classifier;
        min_samples_leaf=1,
        min_samples_split=2,
        min_purity_increase=0.0
    )
    local w = ones(Float32, length(y_train))
    local sdt = SDT.fit(d, X_train, y_train; w, vnames)
    local sdt_preds = SDT.apply(sdt, X_test)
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

d = SDT.DecisionTree(
    SDT.Regressor;
    min_samples_leaf=5,
    min_samples_split=2,
    min_purity_increase=0.0
)
@btime SDT.fit(d, X_train, y_train; vnames);
# 638.855 μs (687 allocations: 50.07 KiB)
@btime build_tree(y_train, X_train; rng=Xoshiro(11));
# 632.191 μs (487 allocations: 42.73 KiB)

d = SDT.DecisionTree(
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
# 102.664 μs (16378 allocations: 512.22 KiB)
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
    local X_train = SX.get_X(dt, :train)
    local X_train = Matrix(hcat(X_train...))
    local y_train = Vector(get_y(dt, :train)[1])
    local X_test = SX.get_X(dt, :test)
    local X_test = Matrix(hcat(X_test...))
    local y_test = Vector(get_y(dt, :test)[1])

    local d = SDT.DecisionTree(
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


using SoleModels
using Graphs
using MetaGraphsNext

function apply!(d::ConstantModel, ::Vector{T}) where T
    return outcome(d)
end

function apply!(d::Atom, instance::SubArray{T}) where T<:SDT.Float
    c = d.value
    return instance[c.metacond.feature.i_variable] < c.threshold ? 1 : 2
end

function apply(graph::MetaGraph{R}, x::SubArray{T}, idx::R)::R where {R<:Unsigned,T<:SDT.Float}
    d = graph[idx].data

    if d isa ConstantModel
        return outcome(d)
    else
        dir = x[d.value.metacond.feature.i_variable] < d.value.threshold ?
            R(1) : R(2)
        idx = idx == one(R) ?
            graph.graph.fadjlist[idx][dir+1] :
            graph.graph.fadjlist[idx][dir]
        apply(graph, x, idx)
    end 
end

function apply(::Type{M}, graph::MetaGraph{R}, X::Matrix{T}, idx::R)::Vector{R} where {M<:SDT.Classifier, R<:Unsigned,T<:SDT.Float}
    nobs = size(X, 1)
    predictions = Vector{R}(undef, nobs)
    for i in 1:nobs
        predictions[i] = apply(graph, view(X, i, :), idx)
    end
    return predictions
end

# function apply(::Type{M}, graph::MetaGraph{R}, X::Matrix{T}, idx::R) where {M<:SDT.Regressor, R<:Unsigned,T<:SDT.Float}
#     nobs = size(X, 1)
#     predictions = Array{T}(undef, nobs)
#     for i in 1:nobs
#         predictions[i] = apply(graph, view(X, i, :), idx)
#     end
#     return predictions
# end

function apply(d::SDT.DecisionGraph{M,R,T}, X::Matrix{T}) where {M<:SDT.AbstractMethod,R<:Unsigned,T<:SDT.Float}
    apply(d.graph.graph_data, d.graph, X, one(R))
end

@btime d=sdt.graph[1].data
@btime instance = $X_test[1,:]
# 17.082 ns (2 allocations: 80 bytes)
@btime @views instance = $X_test[1,:]
# 3.540 ns (0 allocations: 0 bytes)
@btime @view $X_test[1,:]
#  3.540 ns (0 allocations: 0 bytes)
@btime view($X_test, 1, :)
@show typeof(@view X_test[1,:])
instance = @view X_test[1,:]
instance isa SubArray{T} where T<:SDT.Float

@code_warntype SDT.make_tree_graph(SDT.Classifier,UInt32)