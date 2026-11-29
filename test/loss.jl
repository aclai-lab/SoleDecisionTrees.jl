using Test

using SoleDecisionTrees
const SDT = SoleDecisionTrees
using SoleDecisionTrees.Graphs

using RDatasets
using DataFrames
using Random
import DecisionTree as DT

# ---------------------------------------------------------------------------------------- #
#                                         helpers                                          #
# ---------------------------------------------------------------------------------------- #
# shuffled holdout split
function holdout(X, y; train_ratio=0.7, rng=Xoshiro(42))
    idxs = randperm(rng, length(y))
    ntrain = round(Int, train_ratio * length(y))
    tr, te = idxs[1:ntrain], idxs[ntrain+1:end]
    return X[tr, :], y[tr], X[te, :], y[te]
end

accuracy(preds, y) = sum(preds .== y) / length(y)

classcounts(y, rows, classlabels) = [count(==(c), view(y, rows)) for c in classlabels]

# split score computed with DecisionTree.jl's own loss, so the reference is
# independent of SoleDecisionTrees' implementation
function splitscore(dtloss, X, y, rows, feature, threshold, classlabels)
    l = rows[X[rows, feature] .< threshold]
    r = rows[X[rows, feature] .≥ threshold]
    nl, nr = length(l), length(r)
    sl = nl == 0 ? 0.0 : nl * dtloss(classcounts(y, l, classlabels), nl)
    sr = nr == 0 ? 0.0 : nr * dtloss(classcounts(y, r, classlabels), nr)
    return -(sl + sr), l, r
end

# SoleDecisionTree graph navigation:
# fadjlist[v] == [parent (self-loop for the root), left, right] for split nodes
sdt_isleaf(g, v) = length(g.graph.fadjlist[v]) == 1
sdt_children(g, v) = (g.graph.fadjlist[v][2], g.graph.fadjlist[v][3])

Base.@kwdef mutable struct Stats
    errors::Vector{String} = String[]
    leaves::Int = 0
    splits::Int = 0
    split_ties::Int = 0
    label_ties::Int = 0
end

# Walk a DecisionTree.jl tree and a SoleDecisionTree side by side and record any
# difference in `stats` that tie-breaking cannot explain.

# DecisionTree.jl visits features in a random order and labels classes in order of
# first appearance, while SoleDecisionTrees visits features in index order and
# sorts the labels. So two splits with the same score (or two classes with the
# same count) can be resolved differently without either tree being wrong.
# - equal split, or a different split with the same partition: recurse
# - different split, same score, different partition: both are optimal, stop here
# - different leaf label: the class counts at that leaf must be tied
function compare_trees!(stats, dtn, g, v, X, y, rows, classlabels, dtloss)
    dt_leaf, sdt_leaf = dtn isa DT.Leaf, sdt_isleaf(g, v)

    if dt_leaf && sdt_leaf
        stats.leaves += 1
        counts = classcounts(y, rows, classlabels)
        sdt_label = classlabels[Int(g[v].outcome)]
        if dtn.majority != sdt_label
            # a different label is only fine when the class counts are tied
            dt_idx = findfirst(==(dtn.majority), classlabels)
            sdt_idx = Int(g[v].outcome)
            counts[dt_idx] == counts[sdt_idx] == maximum(counts) ?
                (stats.label_ties += 1) :
                push!(stats.errors, "leaf label mismatch, counts=$counts")
        end
        return
    end

    if dt_leaf != sdt_leaf
        push!(stats.errors, "leaf/split mismatch at n=$(length(rows)) (DT leaf=$dt_leaf)")
        return
    end

    stats.splits += 1
    dt_f, dt_t = dtn.featid, dtn.featval
    sdt_f, sdt_t = g[v].feature, g[v].threshold
    sdt_l, sdt_r = sdt_children(g, v)

    if dt_f == sdt_f && isapprox(dt_t, sdt_t)
        l = rows[X[rows, dt_f] .< dt_t]
        r = rows[X[rows, dt_f] .≥ dt_t]
        compare_trees!(stats, dtn.left, g, sdt_l, X, y, l, classlabels, dtloss)
        compare_trees!(stats, dtn.right, g, sdt_r, X, y, r, classlabels, dtloss)
        return
    end

    dt_score, dt_l, dt_r = splitscore(dtloss, X, y, rows, dt_f, dt_t, classlabels)
    sdt_score, s_l, _ = splitscore(dtloss, X, y, rows, sdt_f, sdt_t, classlabels)

    if !isapprox(dt_score, sdt_score; rtol=1e-6)
        push!(stats.errors,
            "different split at n=$(length(rows)): " *
            "DT f=$dt_f<$dt_t ($dt_score) vs SDT f=$sdt_f<$sdt_t ($sdt_score)")
        return
    end

    stats.split_ties += 1
    if sort(dt_l) == sort(s_l)
        # tied features producing the same partition: subtrees must still agree
        compare_trees!(stats, dtn.left, g, sdt_l, X, y, dt_l, classlabels, dtloss)
        compare_trees!(stats, dtn.right, g, sdt_r, X, y, dt_r, classlabels, dtloss)
    end
    return
end

function compare_trees(dt, sdt, X, y, classlabels, dtloss)
    s = Stats()
    compare_trees!(
        s, dt.node, sdt.graph.graph, 1, X, y, collect(eachindex(y)), classlabels, dtloss)
    return s
end

function load(name)
    df, target = if name == "Iris"
        dataset("datasets", "iris"), :Species
    elseif name == "Caravan"
        dataset("ISLR", "Caravan"), :Purchase
    elseif name == "Pima"
        dataset("MASS", "Pima.tr"), :Type
    end
    y = String.(df[!, target])
    Xdf = select(df, Not(target))
    return Matrix{Float64}(Xdf), y, String.(names(Xdf))
end

# ---------------------------------------------------------------------------------------- #
#                                      config test                                         #
# ---------------------------------------------------------------------------------------- #
@testset "loss functions parameters" begin
    @test SDT.DecisionTreeSetup(SDT.Classifier) isa
        SDT.DecisionTreeSetup{SDT.Entropy}
    @test SDT.DecisionTreeSetup(SDT.Classifier, SDT.Entropy) isa
        SDT.DecisionTreeSetup{SDT.Entropy}
    @test SDT.DecisionTreeSetup(SDT.Classifier, SDT.Gini) isa
        SDT.DecisionTreeSetup{SDT.Gini}
    @test SDT.DecisionTreeSetup(SDT.Classifier, SDT.DKM) isa
        SDT.DecisionTreeSetup{SDT.DKM}
    @test SDT.DecisionTreeSetup(SDT.Classifier, SDT.Twoing) isa
        SDT.DecisionTreeSetup{SDT.Twoing}
    @test SDT.DecisionTreeSetup(SDT.Classifier, SDT.Hellinger) isa
        SDT.DecisionTreeSetup{SDT.Hellinger}

    @test SDT.DecisionTreeSetup(SDT.Classifier, SDT.Tsallis) isa
        SDT.DecisionTreeSetup{SDT.Tsallis{2.5f0}}
    @test SDT.DecisionTreeSetup(SDT.Classifier, SDT.Tsallis(1.0)) isa
        SDT.DecisionTreeSetup{SDT.Tsallis{1.0f0}}

    @test SDT.DecisionTreeSetup(SDT.Classifier, SDT.Renyi) isa
        SDT.DecisionTreeSetup{SDT.Renyi{2.5f0}}
    @test SDT.DecisionTreeSetup(SDT.Classifier, SDT.Renyi(1.0)) isa
        SDT.DecisionTreeSetup{SDT.Renyi{1.0f0}}

    @test SDT.DecisionTreeSetup(SDT.Regressor, SDT.Tweedie) isa
        SDT.DecisionTreeSetup{SDT.Tweedie{1.5f0}}
    @test SDT.DecisionTreeSetup(SDT.Regressor, SDT.Tweedie(1.2)) isa
        SDT.DecisionTreeSetup{SDT.Tweedie{1.2f0}}
end

@testset "Tsallis and Renyi order validation" begin
    # Tsallis needs q > 0, Rényi q ≥ 0; both need a finite real order
    for q in (0, 0.0, -0.5, -2, Inf, -Inf, NaN)
        @test_throws ArgumentError SDT.DecisionTreeSetup(SDT.Classifier, SDT.Tsallis(q))
    end
    for q in (-1e-3, -0.5, -2, Inf, -Inf, NaN)
        @test_throws ArgumentError SDT.DecisionTreeSetup(SDT.Classifier, SDT.Renyi(q))
    end
    @test_throws ArgumentError SDT.DecisionTreeSetup(SDT.Classifier, SDT.Tsallis{:a})
    @test_throws ArgumentError SDT.DecisionTreeSetup(SDT.Classifier, SDT.Renyi{:a})
    # an order the floating-point type rounds to zero or to infinity
    @test_throws ArgumentError SDT.DecisionTreeSetup(SDT.Classifier, SDT.Tsallis(1e-60))
    @test_throws ArgumentError SDT.DecisionTreeSetup(SDT.Classifier, SDT.Tsallis(1e60))
    @test_throws ArgumentError SDT.DecisionTreeSetup(SDT.Classifier, SDT.Renyi(1e60))
    @test SDT.DecisionTreeSetup(SDT.Classifier, SDT.Tsallis(1e60); float_resolution=Float64) isa
        SDT.DecisionTreeSetup{SDT.Tsallis{1e60}}

    msg(f) = try f(); "" catch e; sprint(showerror, e) end
    @test occursin("Tsallis order must be positive, got Q = 0",
        msg(() -> SDT.DecisionTreeSetup(SDT.Classifier, SDT.Tsallis(0))))
    @test occursin("Renyi order must be non-negative, got Q = -1",
        msg(() -> SDT.DecisionTreeSetup(SDT.Classifier, SDT.Renyi(-1))))

    # the accepted boundaries: any q > 0 for Tsallis, q = 0 (Hartley) for Rényi,
    # and q = 1 (the Shannon limit) for both
    @test SDT.DecisionTreeSetup(SDT.Classifier, SDT.Tsallis(1e-3)) isa
        SDT.DecisionTreeSetup{SDT.Tsallis{1.0f-3}}
    @test SDT.DecisionTreeSetup(SDT.Classifier, SDT.Renyi(0)) isa
        SDT.DecisionTreeSetup{SDT.Renyi{0.0f0}}
    @test SDT.DecisionTreeSetup(SDT.Classifier, SDT.Tsallis(1)) isa
        SDT.DecisionTreeSetup{SDT.Tsallis{1.0f0}}
    @test SDT.DecisionTreeSetup(SDT.Classifier, SDT.Renyi(1)) isa
        SDT.DecisionTreeSetup{SDT.Renyi{1.0f0}}
    @test (@inferred SDT.check_loss(SDT.Tsallis{2}, Float32)) === SDT.Tsallis{2.0f0}
    @test (@inferred SDT.check_loss(SDT.Renyi{0}, Float64)) === SDT.Renyi{0.0}

    # Rényi of order 0 is the Hartley entropy: the log of the classes present
    for T in (Float32, Float64)
        @test SDT.noderisk(SDT.Renyi{zero(T)}, T[3, 0, 5, 2], T(10)) ≈ log(T(3))
        @test SDT.noderisk(SDT.Renyi{zero(T)}, T[4, 0], T(4)) == 0
    end
end

@testset "loss must match the task" begin
    for L in (SDT.Anova, SDT.FriedmanMSE, SDT.Poisson, SDT.Gamma, SDT.Tweedie, SDT.Tweedie(1.2))
        @test_throws ArgumentError SDT.DecisionTreeSetup(SDT.Classifier, L)
        @test SDT.DecisionTreeSetup(SDT.Regressor, L) isa SDT.DecisionTreeSetup
    end
    for L in (SDT.Gini, SDT.Entropy, SDT.DKM, SDT.Twoing, SDT.Hellinger, SDT.Tsallis, SDT.Renyi(0.5))
        @test_throws ArgumentError SDT.DecisionTreeSetup(SDT.Regressor, L)
        @test SDT.DecisionTreeSetup(SDT.Classifier, L) isa SDT.DecisionTreeSetup
    end

    # the message names the task and the loss
    msg(f) = try f(); "" catch e; sprint(showerror, e) end
    @test msg(() -> SDT.DecisionTreeSetup(SDT.Classifier, SDT.Tweedie(1.2))) ==
        "ArgumentError: Classifier needs a ClassificationLoss, got the regression loss Tweedie{1.2}."
    @test msg(() -> SDT.DecisionTreeSetup(SDT.Regressor, SDT.Gini)) ==
        "ArgumentError: Regressor needs a RegressionLoss, got the classification loss Gini."

    # matching pairs still build without overhead
    @test (@inferred SDT.DecisionTreeSetup(SDT.Regressor, SDT.Gamma)) isa
        SDT.DecisionTreeSetup{SDT.Gamma,Float32}
    SDT.DecisionTreeSetup(SDT.Regressor, SDT.Gamma)
    @test (@allocated SDT.DecisionTreeSetup(SDT.Regressor, SDT.Gamma)) == 0
end

# ---------------------------------------------------------------------------------------- #
#                           settings, datasets and losses to test                          #
# ---------------------------------------------------------------------------------------- #
const SETTINGS = [
    # DecisionTree.jl defaults
    ("DecisionTree", (; min_samples_leaf=1, min_samples_split=2, min_purity_increase=0.0)),
    # rpart defaults
    ("RPart", (; min_samples_leaf=5, min_samples_split=20, min_purity_increase=0.01)),
]

const DATASETS = ["Iris", "Caravan", "Pima"]

# SoleDecisionTrees caps max_depth at 30, so DecisionTree.jl gets the same cap
const MAX_DEPTH = 30

# losses that DecisionTree.jl implements too
const DT_LOSSES = [
    (SDT.Entropy, DT.util.entropy),
    (SDT.Gini, DT.util.gini),
]

# losses only SoleDecisionTrees implements: smoke tests
const SDT_LOSSES = [
    SDT.DKM, SDT.Twoing, SDT.Hellinger,
    (SDT.Tsallis(q) for q in (1.2, 1.5, 1.8, 2.0, 2.5))...,
    (SDT.Renyi(q) for q in (2.0, 2.5, 3.0, 4.0, 5.0))...,
]
# DKM and Hellinger are two-class only
twoclass_only(L) = L === SDT.DKM || L === SDT.Hellinger

# ---------------------------------------------------------------------------------------- #
#                         SoleDecisionTrees vs DecisionTree.jl                             #
# ---------------------------------------------------------------------------------------- #
@testset "SoleDecisionTrees vs DecisionTree.jl" begin
    for name in DATASETS
        X, y, vnames = load(name)
        classlabels = sort(unique(y))
        X_train, y_train, X_test, y_test = holdout(X, y)

        for (setting, p) in SETTINGS, (L, dtloss) in DT_LOSSES
            @testset "$name / $setting / $L" begin
                dt = DT.build_tree(
                    y_train, X_train,
                    0,  # n_subfeatures: use all
                    MAX_DEPTH,
                    p.min_samples_leaf,
                    p.min_samples_split,
                    p.min_purity_increase;
                    loss=dtloss,
                    rng=Xoshiro(42)
                )

                # unit class weights and Float64 match DecisionTree.jl
                # (SoleDecisionTrees defaults to balanced weights and Float32)
                d = SDT.DecisionTreeSetup(
                    SDT.Classifier, L;
                    max_depth=MAX_DEPTH,
                    p...,
                    float_resolution=Float64
                )
                sdt = SDT.SoleDecisionTree(
                    d, X_train, y_train;
                    w=ones(Float64, length(classlabels)),
                    vnames
                )

                s = compare_trees(dt, sdt, X_train, y_train, classlabels, dtloss)
                @test isempty(s.errors)
                isempty(s.errors) || foreach(e -> @info(e), s.errors)

                # when no ties were broken differently, predictions are identical
                if s.split_ties == 0 && s.label_ties == 0
                    @test classlabels[SDT.apply(sdt, X_train)] == DT.apply_tree(dt, X_train)
                    @test classlabels[SDT.apply(sdt, X_test)] == DT.apply_tree(dt, X_test)
                end

                dt_acc = accuracy(DT.apply_tree(dt, X_test), y_test)
                sdt_acc = accuracy(classlabels[SDT.apply(sdt, X_test)], y_test)
            end
        end
    end
end

# ---------------------------------------------------------------------------------------- #
#                       losses without a DecisionTree.jl counterpart                       #
# ---------------------------------------------------------------------------------------- #
@testset "SoleDecisionTrees-only losses" begin
    for name in DATASETS
        X, y, vnames = load(name)
        classlabels = sort(unique(y))
        X_train, y_train, X_test, y_test = holdout(X, y)

        for (setting, p) in SETTINGS, L in SDT_LOSSES
            twoclass_only(L) && length(classlabels) != 2 && continue

            @testset "$name / $setting / $L" begin
                d = SDT.DecisionTreeSetup(SDT.Classifier, L; p...)
                sdt = SDT.SoleDecisionTree(d, X_train, y_train; vnames)
                preds = SDT.apply(sdt, X_test)

                @test length(preds) == length(y_test)
                @test all(in(eachindex(classlabels)), preds)

                # a tree must at least fit its training data better than chance
                train_acc = accuracy(classlabels[SDT.apply(sdt, X_train)], y_train)
                @test train_acc ≥ 1 / length(classlabels)

                @info "$name / $setting / $L" test_acc=accuracy(classlabels[preds], y_test)
            end
        end
    end
end

# ---------------------------------------------------------------------------------------- #
#                               min_purity_increase stopping                               #
# ---------------------------------------------------------------------------------------- #
# on pure noise no split buys a meaningful impurity decrease, so every rule must
# stop at the root. twoing and hellinger score splits on a scale of their own;
# this guards that their stopping rule is still measured as an impurity decrease.
@testset "min_purity_increase stops on noise" begin
    rng = Xoshiro(3)
    X = randn(rng, 2000, 5)
    y = rand(rng, 1:2, 2000)

    for L in (SDT.Gini, SDT.Entropy, SDT.DKM, SDT.Twoing, SDT.Hellinger)
        d = SDT.DecisionTreeSetup(
            SDT.Classifier, L; max_depth=12, min_purity_increase=0.01
        )
        sdt = SDT.SoleDecisionTree(d, X, y)
        @test nv(sdt.graph.graph) == 1
    end
end

# ---------------------------------------------------------------------------------------- #
#                            Tsallis and Rényi at q = 1                                    #
# ---------------------------------------------------------------------------------------- #
# both families tend to Shannon entropy as q → 1, so q = 1 must behave as Entropy
@testset "Tsallis{1} and Renyi{1} fall back to Entropy" begin
    for T in (Float32, Float64), nc in (T[3, 1], T[2, 2, 5], T[7, 0, 0])
        nt = sum(nc)
        h = SDT.noderisk(SDT.Entropy, nc, nt)
        @test SDT.noderisk(SDT.Tsallis{one(T)}, nc, nt) == h
        @test SDT.noderisk(SDT.Renyi{one(T)}, nc, nt) == h
        # and the general formula converges to the same value
        @test SDT.noderisk(SDT.Tsallis{T(1.001)}, nc, nt) ≈ h rtol = 1e-2
        @test SDT.noderisk(SDT.Renyi{T(1.001)}, nc, nt) ≈ h rtol = 1e-2
    end

    X, y, vnames = load("Iris")
    entropy_tree = SDT.SoleDecisionTree(
        SDT.DecisionTreeSetup(SDT.Classifier, SDT.Entropy), X, y; vnames
    )
    for L in (SDT.Tsallis(1), SDT.Renyi(1.0))
        sdt = SDT.SoleDecisionTree(SDT.DecisionTreeSetup(SDT.Classifier, L), X, y; vnames)
        @test SDT.apply(sdt, X) == SDT.apply(entropy_tree, X)
    end
end
