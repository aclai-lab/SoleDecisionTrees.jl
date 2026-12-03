using SoleDecisionTrees
const SDT = SoleDecisionTrees

using DecisionTree
const DT = DecisionTree

using BenchmarkTools
using RDatasets
using DataFrames
using Random

# shuffled holdout split
function holdout(X, y; train_ratio=0.7, rng=Xoshiro(42))
    idxs = randperm(rng, length(y))
    ntrain = round(Int, train_ratio * length(y))
    tr, te = idxs[1:ntrain], idxs[ntrain+1:end]
    return X[tr, :], y[tr], X[te, :], y[te]
end

load_df = Dict(
    "Iris" => (dataset("datasets", "iris"), :Species),
    "Caravan" => (dataset("ISLR", "Caravan"), :Purchase),
    "Pima" => (dataset("MASS", "Pima.tr"), :Type),
    "Boston" => (dataset("MASS", "Boston"), :MedV)
)

# ---------------------------------------------------------------------------------------- #
#                                 random forest: settings                                  #
# ---------------------------------------------------------------------------------------- #
# Both forests get the same shape: same number of trees, same row subsample, same
# number of features tried at each split (round(√p), DecisionTree's default), so the
# trees have comparable sizes and the comparison measures apply only.
# DT.apply_forest runs single-threaded by default, like SDT.apply.
ntrees = 25
bootstrap = 0.7
max_depth = 30

# ---------------------------------------------------------------------------------------- #
#                                          Iris                                            #
# ---------------------------------------------------------------------------------------- #
name = "Iris"

df, target = load_df[name]
Xdf = select(df, Not(target))
X = Matrix{Float64}(Xdf)
y = df[!, target]
X_train, y_train, X_test, y_test = holdout(X, y)

s = SDT.RandomForestSetup(
    SDT.Classifier,
    SDT.Entropy;
    ###
    ntrees,
    bootstrap,
    max_depth,
    ###
    max_features=SDT.Sqrt,
    balance_weights=SDT.None,
    min_samples_leaf=1,
    min_samples_split=10,
    min_purity_increase=0.01,
    seed=42,
    float_resolution=Float64
)
srf = SDT.SoleRandomForest(s, X_train, y_train)

drf = DT.build_forest(
    y_train,
    X_train,
    -1,
    ntrees,
    bootstrap,
    max_depth,
    1,
    10,
    0.01;
    rng=Xoshiro(42)
)

Xq = Float64.(X_test)
Xdt = X_test

predict_sdt = srf.classlabels[SDT.apply(srf, Xq)]
predict_dt = DT.apply_forest(drf, Xdt)

accuracy_sdt = sum(predict_sdt .== string.(y_test)) / length(y_test)
accuracy_dt = sum(predict_dt .== string.(y_test)) / length(y_test)

println("Sdt: $accuracy_sdt. Dt: $accuracy_dt")





# # ---------------------------------------------------------------------------------------- #
# #                              random forest: classification                               #
# # ---------------------------------------------------------------------------------------- #
# for name in ("Iris", "Caravan", "Pima"), Float64 in (Float32, Float64)
#     df, target = load_df[name]
#     Xdf = select(df, Not(target))
#     X = Matrix{Float64}(Xdf)
#     y = df[!, target]
#     X_train, y_train, X_test, _ = holdout(X, y)
#     k = round(Int, sqrt(size(X, 2)))

#     s = SDT.RandomForestSetup(
#         SDT.Classifier,
#         SDT.Entropy;
#         ntrees,
#         bootstrap,
#         max_depth,
#         max_features=SDT.NFeats(k),
#         balance_weights=SDT.None,
#         min_samples_leaf=1,
#         min_samples_split=2,
#         min_purity_increase=0.0,
#         float_resolution=Float64
#     )
#     srf = SDT.SoleRandomForest(s, X_train, y_train)
#     drf = DT.build_forest(y_train, X_train, k, ntrees, bootstrap, max_depth, 1, 2, 0.0;
#         rng=Xoshiro(42))

#     Xq = Float64.(X_test)
#     Xdt = X_test

#     b_sdt = @benchmark SDT.apply($srf, $Xq)
#     b_dt = @benchmark DT.apply_forest($drf, $Xdt)

#     record_rf!(name, "class", Float64, size(Xq, 1), nforestnodes(srf), b_sdt, b_dt)
# end

# # ---------------------------------------------------------------------------------------- #
# #                                random forest: regression                                 #
# # ---------------------------------------------------------------------------------------- #
# for name in ("Boston",), Float64 in (Float32, Float64)
#     df, target = load_df[name]
#     Xdf = select(df, Not(target))
#     X = Matrix{Float64}(Xdf)
#     y = Float64.(df[!, target])
#     X_train, y_train, X_test, _ = holdout(X, y)
#     k = round(Int, sqrt(size(X, 2)))

#     s = SDT.RandomForestSetup(
#         SDT.Regressor;
#         ntrees,
#         bootstrap,
#         max_depth,
#         max_features=SDT.NFeats(k),
#         min_samples_leaf=5,
#         min_samples_split=2,
#         min_purity_increase=0.0,
#         float_resolution=Float64
#     )
#     srf = SDT.SoleRandomForest(s, X_train, y_train)
#     drf = DT.build_forest(y_train, X_train, k, ntrees, bootstrap, max_depth, 5, 2, 0.0;
#         rng=Xoshiro(42))

#     Xq = Float64.(X_test)
#     Xdt = X_test

#     b_sdt = @benchmark SDT.apply($srf, $Xq)
#     b_dt = @benchmark DT.apply_forest($drf, $Xdt)

#     record_rf!(name, "regr", Float64, size(Xq, 1), nforestnodes(srf), b_sdt, b_dt)
# end

