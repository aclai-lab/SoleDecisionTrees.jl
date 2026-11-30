using Test

using SoleDecisionTrees
const SDT = SoleDecisionTrees

using RDatasets
using DataFrames
using Random
import DecisionTree as DT

# ---------------------------------------------------------------------------------------- #
#                                         helpers                                          #
# ---------------------------------------------------------------------------------------- #
# shuffled holdout split
function rf_holdout(X, y, rng; train_ratio=0.7)
    idxs = randperm(rng, length(y))
    ntrain = round(Int, train_ratio * length(y))
    tr, te = idxs[1:ntrain], idxs[ntrain+1:end]
    return X[tr, :], y[tr], X[te, :], y[te]
end

rf_mean(v) = sum(v) / length(v)
rf_rmse(ŷ, y) = sqrt(rf_mean(abs2.(ŷ .- y)))
rf_accuracy(ŷ, y) = rf_mean(ŷ .== y)

function rf_load(name)
    df, target = if name == "Iris"
        dataset("datasets", "iris"), :Species
    elseif name == "Pima"
        dataset("MASS", "Pima.tr"), :Type
    elseif name == "Boston"
        dataset("MASS", "Boston"), :MedV
    end
    return Matrix{Float64}(select(df, Not(target))), df[!, target]
end

# every comparison is recorded here and printed as a table at the end of the file
const RF_RESULTS = Any[]

# the per-split scores are kept too, for the per-loss ranking
record!(loss, data, metric, sdt, dt) = push!(RF_RESULTS, (;
    loss=string(loss), data, metric, sdt=rf_mean(sdt), dt=rf_mean(dt),
    sdt_runs=copy(sdt), dt_runs=copy(dt)
))

rf_std(v) = sqrt(sum(abs2, v .- rf_mean(v)) / (length(v) - 1))

function print_table(header, rows)
    widths = [
        maximum(length(row[i]) for row in (header, rows...)) for i in eachindex(header)]
    line(row) = join((rpad(c, w) for (c, w) in zip(row, widths)), "  ")
    println(line(header))
    println(join(("-"^w for w in widths), "  "))
    foreach(row -> println(line(row)), rows)
end

# one table per dataset: every loss ranked best first, with the spread of its score
# over the holdout splits, and DecisionTree.jl's forest as a reference line
function print_by_loss(results)
    fmt(x) = string(round(x; digits=4))
    header = ("rank", "loss", "mean", "std", "min", "max", "vs DT")
    for data in unique(r.data for r in results)
        rs = filter(r -> r.data == data, results)
        metric = first(rs).metric
        higher = metric == "accuracy"
        sort!(rs; by=r -> r.sdt, rev=higher)

        dt = first(rs).dt_runs
        rows = [(string(i), r.loss, fmt(r.sdt), fmt(rf_std(r.sdt_runs)),
                 fmt(minimum(r.sdt_runs)), fmt(maximum(r.sdt_runs)),
                 (r.sdt ≥ r.dt ? "+" : "") * fmt(r.sdt - r.dt))
                for (i, r) in enumerate(rs)]
        push!(rows, ("-", "DecisionTree.jl", fmt(rf_mean(dt)), fmt(rf_std(dt)),
                     fmt(minimum(dt)), fmt(maximum(dt)), ""))

        println("\n$data, $metric ($(higher ? "higher" : "lower") is better)")
        print_table(header, rows)
    end
end

function print_results(results)
    fmt(x) = string(round(x; digits=4))
    header = ("loss", "dataset", "metric", "SoleRF", "DT", "Δ", "better")
    rows = map(results) do r
        Δ = r.sdt - r.dt
        # accuracy: higher is better; rmse: lower is better
        sdt_wins = r.metric == "accuracy" ? Δ > 0 : Δ < 0
        better = isapprox(r.sdt, r.dt; atol=1e-12) ? "tie" : sdt_wins ? "SoleRF" : "DT"
        (r.loss, r.data, r.metric, fmt(r.sdt), fmt(r.dt), (Δ ≥ 0 ? "+" : "") * fmt(Δ),
            better)
    end
    println()
    print_table(header, rows)
    println("\nmean over $RF_NSEEDS holdout splits, $RF_NTREES trees per forest")
end

const RF_NSEEDS = 20
const RF_NTREES = 50
const RF_FRACTION = 0.7

# DecisionTree.jl forest defaults (classification: leaf 1, split 2; regression: leaf 5),
# max_depth capped at 30 as SoleRandomForest requires, Float64 as DecisionTree.jl uses
rf_classifier(L=SDT.Entropy; seed=1) = SDT.RandomForestSetup(
    SDT.Classifier, L;
    max_depth=30, min_samples_leaf=1, min_samples_split=2, min_purity_increase=0.0,
    ntrees=RF_NTREES, fraction=RF_FRACTION, seed, float_resolution=Float64
)

rf_regressor(L=SDT.Anova; seed=1) = SDT.RandomForestSetup(
    SDT.Regressor, L;
    max_depth=30, min_samples_leaf=5, min_samples_split=2, min_purity_increase=0.0,
    ntrees=RF_NTREES, fraction=RF_FRACTION, seed, float_resolution=Float64
)

# SoleRandomForest does not subsample features, so DecisionTree.jl is given every
# feature at every split (n_subfeatures = nfeats): both are then bagged trees
dt_forest(y, X, seed; min_samples_leaf) = DT.build_forest(
    y, X, size(X, 2), RF_NTREES, RF_FRACTION, 30, min_samples_leaf, 2, 0.0;
    rng=Xoshiro(seed)
)

# test-set accuracy of SoleRandomForest(L) and of DecisionTree.jl over RF_NSEEDS splits
function classification_runs(L, X, y)
    classlabels = sort(unique(y))
    sdt_acc, dt_acc = Float64[], Float64[]
    for seed in 1:RF_NSEEDS
        X_train, y_train, X_test, y_test = rf_holdout(X, y, Xoshiro(seed))

        rf = SDT.SoleRandomForest(rf_classifier(L; seed), X_train, y_train)
        push!(sdt_acc, rf_accuracy(classlabels[SDT.apply(rf, X_test)], y_test))

        dt = dt_forest(y_train, X_train, seed; min_samples_leaf=1)
        push!(dt_acc, rf_accuracy(DT.apply_forest(dt, X_test), y_test))
    end
    return sdt_acc, dt_acc
end

# test-set rmse of SoleRandomForest(L) and of DecisionTree.jl over RF_NSEEDS splits
function regression_runs(L, X, y)
    sdt_rmse, dt_rmse = Float64[], Float64[]
    for seed in 1:RF_NSEEDS
        X_train, y_train, X_test, y_test = rf_holdout(X, y, Xoshiro(seed))

        rf = SDT.SoleRandomForest(rf_regressor(L; seed), X_train, y_train)
        push!(sdt_rmse, rf_rmse(SDT.apply(rf, X_test), y_test))

        dt = dt_forest(y_train, X_train, seed; min_samples_leaf=5)
        push!(dt_rmse, rf_rmse(DT.apply_forest(dt, X_test), y_test))
    end
    return sdt_rmse, dt_rmse
end

# ---------------------------------------------------------------------------------------- #
#                       accuracy parity with DecisionTree.jl forests                       #
# ---------------------------------------------------------------------------------------- #
# the two forests draw different bootstrap samples, and SoleRandomForest weighs every
# bootstrap with `balance_weights` while DecisionTree.jl uses unit weights, so their
# predictions are not expected to match one by one. their test-set accuracy is
# compared over many holdout splits instead:
# - `mean_Δ`: |difference of the mean accuracies| over all splits
# - `max_Δ`:  |accuracy difference| on any single split
# Pima is small and imbalanced, so class weighting moves its accuracy the most.
const RF_CLASSIFICATION_PARITY = [
    # name    mean_Δ  max_Δ
    ("Iris",  0.02,   0.07),
    ("Pima",  0.04,   0.12),
]

@testset "forest accuracy parity with DecisionTree.jl: $name" for (name, mean_Δ, max_Δ) in
        RF_CLASSIFICATION_PARITY
    X, y = rf_load(name)
    y = String.(y)

    # DecisionTree.jl forests always split on entropy
    sdt_acc, dt_acc = classification_runs(SDT.Entropy, X, y)

    @test abs(rf_mean(sdt_acc) - rf_mean(dt_acc)) ≤ mean_Δ
    @test maximum(abs.(sdt_acc .- dt_acc)) ≤ max_Δ
end

@testset "forest rmse parity with DecisionTree.jl: Boston" begin
    X, y = rf_load("Boston")
    y = Float64.(y)

    # DecisionTree.jl regression forests minimise squared error, i.e. Anova
    sdt_rmse, dt_rmse = regression_runs(SDT.Anova, X, y)
    Δ = abs.(sdt_rmse .- dt_rmse) ./ dt_rmse

    # relative rmse difference: at most 10% on any split, 3% on average
    @test abs(rf_mean(sdt_rmse) - rf_mean(dt_rmse)) / rf_mean(dt_rmse) ≤ 0.03
    @test maximum(Δ) ≤ 0.10
end

# ---------------------------------------------------------------------------------------- #
#                                classification losses                                     #
# ---------------------------------------------------------------------------------------- #
# the loss reaches every tree through `setup.dtsetup`, so any classification rule can
# grow a forest. DecisionTree.jl has only the entropy forest, so each rule is held to
# the entropy forest's mean accuracy: it may fall short of it by at most `tol`.
# DKM and Hellinger are two-class only, so they run on Pima alone.
const RF_CLASSIFICATION_LOSSES = [
    # loss          datasets          tol
    (SDT.Entropy,   ("Iris", "Pima"), 0.03),
    (SDT.Gini,      ("Iris", "Pima"), 0.03),
    (SDT.Twoing,    ("Iris", "Pima"), 0.03),
    (SDT.Tsallis,   ("Iris", "Pima"), 0.03),
    (SDT.Renyi,     ("Iris", "Pima"), 0.03),
    (SDT.DKM,       ("Pima",),        0.04),
    (SDT.Hellinger, ("Pima",),        0.04),
]

@testset "forest loss $L: $name" for (L, names, tol) in RF_CLASSIFICATION_LOSSES,
        name in names
    X, y = rf_load(name)
    y = String.(y)

    sdt_acc, dt_acc = classification_runs(L, X, y)
    record!(L, name, "accuracy", sdt_acc, dt_acc)

    @test rf_mean(sdt_acc) ≥ rf_mean(dt_acc) - tol
end

# ---------------------------------------------------------------------------------------- #
#                                   regression losses                                      #
# ---------------------------------------------------------------------------------------- #
# Boston's target (median house value) is strictly positive, so every regression rule
# applies. each is held to DecisionTree.jl's squared-error forest: its mean rmse may
# exceed DecisionTree.jl's by at most `tol`, relative. FriedmanMSE selects the same
# splits as Anova, so it gets Anova's bound; the deviance losses optimise a different
# criterion than rmse measures, so they get more room.
const RF_REGRESSION_LOSSES = [
    # loss              tol
    (SDT.Anova,         0.03),
    (SDT.FriedmanMSE,   0.03),
    (SDT.Poisson,       0.08),
    (SDT.Gamma,         0.10),
    (SDT.Tweedie,       0.08),
]

@testset "forest loss $L: Boston" for (L, tol) in RF_REGRESSION_LOSSES
    X, y = rf_load("Boston")
    y = Float64.(y)

    sdt_rmse, dt_rmse = regression_runs(L, X, y)
    record!(L, "Boston", "rmse", sdt_rmse, dt_rmse)

    @test rf_mean(sdt_rmse) ≤ (1 + tol) * rf_mean(dt_rmse)
end

# ---------------------------------------------------------------------------------------- #
#                                         summary                                          #
# ---------------------------------------------------------------------------------------- #
print_results(RF_RESULTS)
print_by_loss(RF_RESULTS)
