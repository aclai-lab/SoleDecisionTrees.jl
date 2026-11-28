using Test

using SoleDecisionTrees
const SDT = SoleDecisionTrees

using BenchmarkTools
using RDatasets
using DataFrames
using Random
import DecisionTree as DT

# shuffled holdout split (replaces SoleXplorer.setup_dataset / get_X / get_y)
function holdout(X, y; train_ratio=0.7, rng=Xoshiro(42))
    idxs = randperm(rng, length(y))
    ntrain = round(Int, train_ratio * length(y))
    tr, te = idxs[1:ntrain], idxs[ntrain+1:end]
    return X[tr, :], y[tr], X[te, :], y[te]
end

# reference accuracy from DecisionTree.jl (entropy loss, all features)
function dt_accuracy(
    X_train, y_train, X_test, y_test;
    min_samples_leaf, min_samples_split, min_purity_increase
)
    model = DT.build_tree(
        y_train, X_train,
        0,  # n_subfeatures: use all
        -1, # max_depth: unlimited
        min_samples_leaf,
        min_samples_split,
        min_purity_increase;
        rng=Xoshiro(42)
    )
    preds = DT.apply_tree(model, X_test)
    return sum(preds .== y_test) / length(y_test)
end

# ---------------------------------------------------------------------------- #
#                                config test                                   #
# ---------------------------------------------------------------------------- #
@info "loss functions parameters"
d = SDT.DecisionTreeSetup(SDT.Classifier;)
@test d isa SDT.DecisionTreeSetup{SDT.Entropy}

d = SDT.DecisionTreeSetup(SDT.Classifier, SDT.Entropy)
@test d isa SDT.DecisionTreeSetup{SDT.Entropy}

d = SDT.DecisionTreeSetup(SDT.Classifier, SDT.Gini)
@test d isa SDT.DecisionTreeSetup{SDT.Gini}

d = SDT.DecisionTreeSetup(SDT.Classifier, SDT.DKM)
@test d isa SDT.DecisionTreeSetup{SDT.DKM}

d = SDT.DecisionTreeSetup(SDT.Classifier, SDT.Twoing)
@test d isa SDT.DecisionTreeSetup{SDT.Twoing}

d = SDT.DecisionTreeSetup(SDT.Classifier, SDT.Hellinger)
@test d isa SDT.DecisionTreeSetup{SDT.Hellinger}

d = SDT.DecisionTreeSetup(SDT.Classifier, SDT.Tsallis)
@test d isa SDT.DecisionTreeSetup{SDT.Tsallis{2.5f0}}
d = SDT.DecisionTreeSetup(SDT.Classifier, SDT.Tsallis(1.0))
@test d isa SDT.DecisionTreeSetup{SDT.Tsallis{1.0f0}}

d = SDT.DecisionTreeSetup(SDT.Classifier, SDT.Renyi)
@test d isa SDT.DecisionTreeSetup{SDT.Renyi{2.5f0}}
d = SDT.DecisionTreeSetup(SDT.Classifier, SDT.Renyi(1.0))
@test d isa SDT.DecisionTreeSetup{SDT.Renyi{1.0f0}}

d = SDT.DecisionTreeSetup(SDT.Classifier, SDT.Tweedie)
@test d isa SDT.DecisionTreeSetup{SDT.Tweedie{1.5f0}}
d = SDT.DecisionTreeSetup(SDT.Classifier, SDT.Tweedie(1.0))
@test d isa SDT.DecisionTreeSetup{SDT.Tweedie{1.0f0}}

@info "DecisionTree settings"
# ---------------------------------------------------------------------------- #
#                                 iris test                                    #
# ---------------------------------------------------------------------------- #
@show "Iris"
iris_df = dataset("datasets", "iris")
y = String.(iris_df.Species)
Xdf = select(iris_df, Not(:Species))
X = Matrix{Float64}(Xdf)
vnames = String.(names(Xdf))

classlabels = sort(unique(y))  # matches SDT's sorted label encoding
X_train, y_train, X_test, y_test = holdout(X, y)

dt_acc = dt_accuracy(
    X_train, y_train, X_test, y_test;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)
println("DecisionTree.jl accuracy: ", dt_acc)
w = ones(Float32, length(y_train))

d = SDT.DecisionTreeSetup(
    SDT.Classifier,
    SDT.Entropy;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)
sdt = SDT.SoleDecisionTree(d, X_train, y_train; w, vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("Entropy accuracy: ", sdt_accuracy)

d = SDT.DecisionTreeSetup(
    SDT.Classifier,
    SDT.Gini;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)
sdt = SDT.SoleDecisionTree(d, X_train, y_train; w, vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("Gini accuracy: ", sdt_accuracy)

d = SDT.DecisionTreeSetup(
    SDT.Classifier,
    SDT.Twoing;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)
sdt = SDT.SoleDecisionTree(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("Twoing accuracy: ", sdt_accuracy)

qvec =[1.2, 1.5, 1.8, 2.0, 2.5]
for q in qvec
    local d = SDT.DecisionTreeSetup(
        SDT.Classifier,
        SDT.Tsallis(q);
        min_samples_leaf=1,
        min_samples_split=2,
        min_purity_increase=0.0
    )
    local sdt = SDT.SoleDecisionTree(d, X_train, y_train; vnames)
    local sdt_preds = classlabels[SDT.apply(sdt, X_test)]
    local sdt_accuracy = mean(sdt_preds .== y_test)
    println("Tsallis($q) accuracy: ", sdt_accuracy)
end

qvec =[2.0, 2.5, 3.0, 4.0, 5.0]
for q in qvec
    local d = SDT.DecisionTreeSetup(
        SDT.Classifier,
        SDT.Renyi(q);
        min_samples_leaf=1,
        min_samples_split=2,
        min_purity_increase=0.0
    )
    local sdt = SDT.SoleDecisionTree(d, X_train, y_train; vnames)
    local sdt_preds = classlabels[SDT.apply(sdt, X_test)]
    local sdt_accuracy = mean(sdt_preds .== y_test)
    println("Renyi($q) accuracy: ", sdt_accuracy)
end

# ---------------------------------------------------------------------------- #
#                                caravan test                                  #
# ---------------------------------------------------------------------------- #
@show "Caravan"
df = dataset("ISLR", "Caravan")
y = String.(df.Purchase)
Xdf = select(df, Not(:Purchase))
X = Matrix{Float64}(Xdf)
vnames = String.(names(Xdf))

classlabels = sort(unique(y))  # matches SDT's sorted label encoding
X_train, y_train, X_test, y_test = holdout(X, y)

dt_acc = dt_accuracy(
    X_train, y_train, X_test, y_test;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)
println("DecisionTree.jl accuracy: ", dt_acc)

d = SDT.DecisionTreeSetup(
    SDT.Classifier,
    SDT.Entropy;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)
sdt = SDT.SoleDecisionTree(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("Entropy accuracy: ", sdt_accuracy)

d = SDT.DecisionTreeSetup(
    SDT.Classifier,
    SDT.Gini;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)
sdt = SDT.SoleDecisionTree(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("Gini accuracy: ", sdt_accuracy)

d = SDT.DecisionTreeSetup(
    SDT.Classifier,
    SDT.DKM;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)
sdt = SDT.SoleDecisionTree(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("DKM accuracy: ", sdt_accuracy)

d = SDT.DecisionTreeSetup(
    SDT.Classifier,
    SDT.Twoing;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)
sdt = SDT.SoleDecisionTree(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("Twoing accuracy: ", sdt_accuracy)

d = SDT.DecisionTreeSetup(
    SDT.Classifier,
    SDT.Hellinger;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)
sdt = SDT.SoleDecisionTree(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("Hellinger accuracy: ", sdt_accuracy)

qvec =[1.2, 1.5, 1.8, 2.0, 2.5]
for q in qvec
    local d = SDT.DecisionTreeSetup(
        SDT.Classifier,
        SDT.Tsallis(q);
        min_samples_leaf=1,
        min_samples_split=2,
        min_purity_increase=0.0
    )
    local sdt = SDT.SoleDecisionTree(d, X_train, y_train; vnames)
    local sdt_preds = classlabels[SDT.apply(sdt, X_test)]
    local sdt_accuracy = mean(sdt_preds .== y_test)
    println("Tsallis($q) accuracy: ", sdt_accuracy)
end

qvec =[2.0, 2.5, 3.0, 4.0, 5.0]
for q in qvec
    local d = SDT.DecisionTreeSetup(
        SDT.Classifier,
        SDT.Renyi(q);
        min_samples_leaf=1,
        min_samples_split=2,
        min_purity_increase=0.0
    )
    local sdt = SDT.SoleDecisionTree(d, X_train, y_train; vnames)
    local sdt_preds = classlabels[SDT.apply(sdt, X_test)]
    local sdt_accuracy = mean(sdt_preds .== y_test)
    println("Renyi($q) accuracy: ", sdt_accuracy)
end

# ---------------------------------------------------------------------------- #
#                                  pima test                                   #
# ---------------------------------------------------------------------------- #
@show "Pima"
pima_df = dataset("MASS", "Pima.tr")
y = String.(pima_df.Type)
Xdf = select(pima_df, Not(:Type))
X = Matrix{Float64}(Xdf)
vnames = String.(names(Xdf))

classlabels = sort(unique(y))  # matches SDT's sorted label encoding
X_train, y_train, X_test, y_test = holdout(X, y)

dt_acc = dt_accuracy(
    X_train, y_train, X_test, y_test;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)
println("DecisionTree.jl accuracy: ", dt_acc)

d = SDT.DecisionTreeSetup(
    SDT.Classifier,
    SDT.Entropy;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)
sdt = SDT.SoleDecisionTree(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("Entropy accuracy: ", sdt_accuracy)

d = SDT.DecisionTreeSetup(
    SDT.Classifier,
    SDT.Gini;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)
sdt = SDT.SoleDecisionTree(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("Gini accuracy: ", sdt_accuracy)

d = SDT.DecisionTreeSetup(
    SDT.Classifier,
    SDT.DKM;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)
sdt = SDT.SoleDecisionTree(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("DKM accuracy: ", sdt_accuracy)

d = SDT.DecisionTreeSetup(
    SDT.Classifier,
    SDT.Twoing;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)
sdt = SDT.SoleDecisionTree(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("Twoing accuracy: ", sdt_accuracy)

d = SDT.DecisionTreeSetup(
    SDT.Classifier,
    SDT.Hellinger;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)
sdt = SDT.SoleDecisionTree(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("Hellinger accuracy: ", sdt_accuracy)

qvec =[1.2, 1.5, 1.8, 2.0, 2.5]
for q in qvec
    local d = SDT.DecisionTreeSetup(
        SDT.Classifier,
        SDT.Tsallis(q);
        min_samples_leaf=1,
        min_samples_split=2,
        min_purity_increase=0.0
    )
    local sdt = SDT.SoleDecisionTree(d, X_train, y_train; vnames)
    local sdt_preds = classlabels[SDT.apply(sdt, X_test)]
    local sdt_accuracy = mean(sdt_preds .== y_test)
    println("Tsallis($q) accuracy: ", sdt_accuracy)
end

qvec =[2.0, 2.5, 3.0, 4.0, 5.0]
for q in qvec
    local d = SDT.DecisionTreeSetup(
        SDT.Classifier,
        SDT.Renyi(q);
        min_samples_leaf=1,
        min_samples_split=2,
        min_purity_increase=0.0
    )
    local sdt = SDT.SoleDecisionTree(d, X_train, y_train; vnames)
    local sdt_preds = classlabels[SDT.apply(sdt, X_test)]
    local sdt_accuracy = mean(sdt_preds .== y_test)
    println("Renyi($q) accuracy: ", sdt_accuracy)
end

@info "RPart settings"
# ---------------------------------------------------------------------------- #
#                                 iris test                                    #
# ---------------------------------------------------------------------------- #
@show "Iris"
iris_df = dataset("datasets", "iris")
y = String.(iris_df.Species)
Xdf = select(iris_df, Not(:Species))
X = Matrix{Float64}(Xdf)
vnames = String.(names(Xdf))

classlabels = sort(unique(y))  # matches SDT's sorted label encoding
X_train, y_train, X_test, y_test = holdout(X, y)

dt_acc = dt_accuracy(
    X_train, y_train, X_test, y_test;
    min_samples_leaf=5,
    min_samples_split=20,
    min_purity_increase=0.01
)
println("DecisionTree.jl accuracy: ", dt_acc)

d = SDT.DecisionTreeSetup(
    SDT.Classifier,
    SDT.Entropy;
    min_samples_leaf=5,
    min_samples_split=20,
    min_purity_increase=0.01
)
sdt = SDT.SoleDecisionTree(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("Entropy accuracy: ", sdt_accuracy)

d = SDT.DecisionTreeSetup(
    SDT.Classifier,
    SDT.Gini;
    min_samples_leaf=5,
    min_samples_split=20,
    min_purity_increase=0.01
)
sdt = SDT.SoleDecisionTree(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("Gini accuracy: ", sdt_accuracy)

d = SDT.DecisionTreeSetup(
    SDT.Classifier,
    SDT.Twoing;
    min_samples_leaf=5,
    min_samples_split=20,
    min_purity_increase=0.01
)
sdt = SDT.SoleDecisionTree(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("Twoing accuracy: ", sdt_accuracy)

qvec =[1.2, 1.5, 1.8, 2.0, 2.5]
for q in qvec
    local d = SDT.DecisionTreeSetup(
        SDT.Classifier,
        SDT.Tsallis(q);
        min_samples_leaf=1,
        min_samples_split=2,
        min_purity_increase=0.0
    )
    local sdt = SDT.SoleDecisionTree(d, X_train, y_train; vnames)
    local sdt_preds = classlabels[SDT.apply(sdt, X_test)]
    local sdt_accuracy = mean(sdt_preds .== y_test)
    println("Tsallis($q) accuracy: ", sdt_accuracy)
end

qvec =[2.0, 2.5, 3.0, 4.0, 5.0]
for q in qvec
    local d = SDT.DecisionTreeSetup(
        SDT.Classifier,
        SDT.Renyi(q);
        min_samples_leaf=1,
        min_samples_split=2,
        min_purity_increase=0.0
    )
    local sdt = SDT.SoleDecisionTree(d, X_train, y_train; vnames)
    local sdt_preds = classlabels[SDT.apply(sdt, X_test)]
    local sdt_accuracy = mean(sdt_preds .== y_test)
    println("Renyi($q) accuracy: ", sdt_accuracy)
end

# ---------------------------------------------------------------------------- #
#                                caravan test                                  #
# ---------------------------------------------------------------------------- #
@show "Caravan"
df = dataset("ISLR", "Caravan")
y = String.(df.Purchase)
Xdf = select(df, Not(:Purchase))
X = Matrix{Float64}(Xdf)
vnames = String.(names(Xdf))

classlabels = sort(unique(y))  # matches SDT's sorted label encoding
X_train, y_train, X_test, y_test = holdout(X, y)

dt_acc = dt_accuracy(
    X_train, y_train, X_test, y_test;
    min_samples_leaf=5,
    min_samples_split=20,
    min_purity_increase=0.01
)
println("DecisionTree.jl accuracy: ", dt_acc)

d = SDT.DecisionTreeSetup(
    SDT.Classifier,
    SDT.Entropy;
    min_samples_leaf=5,
    min_samples_split=20,
    min_purity_increase=0.01
)
sdt = SDT.SoleDecisionTree(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("Entropy accuracy: ", sdt_accuracy)

d = SDT.DecisionTreeSetup(
    SDT.Classifier,
    SDT.Gini;
    min_samples_leaf=5,
    min_samples_split=20,
    min_purity_increase=0.01
)
sdt = SDT.SoleDecisionTree(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("Gini accuracy: ", sdt_accuracy)

d = SDT.DecisionTreeSetup(
    SDT.Classifier,
    SDT.DKM;
    min_samples_leaf=5,
    min_samples_split=20,
    min_purity_increase=0.01
)
sdt = SDT.SoleDecisionTree(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("DKM accuracy: ", sdt_accuracy)

d = SDT.DecisionTreeSetup(
    SDT.Classifier,
    SDT.Twoing;
    min_samples_leaf=5,
    min_samples_split=20,
    min_purity_increase=0.01
)
sdt = SDT.SoleDecisionTree(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("Twoing accuracy: ", sdt_accuracy)

d = SDT.DecisionTreeSetup(
    SDT.Classifier,
    SDT.Hellinger;
    min_samples_leaf=5,
    min_samples_split=20,
    min_purity_increase=0.01
)
sdt = SDT.SoleDecisionTree(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("Hellinger accuracy: ", sdt_accuracy)

qvec =[1.2, 1.5, 1.8, 2.0, 2.5]
for q in qvec
    local d = SDT.DecisionTreeSetup(
        SDT.Classifier,
        SDT.Tsallis(q);
        min_samples_leaf=1,
        min_samples_split=2,
        min_purity_increase=0.0
    )
    local sdt = SDT.SoleDecisionTree(d, X_train, y_train; vnames)
    local sdt_preds = classlabels[SDT.apply(sdt, X_test)]
    local sdt_accuracy = mean(sdt_preds .== y_test)
    println("Tsallis($q) accuracy: ", sdt_accuracy)
end

qvec =[2.0, 2.5, 3.0, 4.0, 5.0]
for q in qvec
    local d = SDT.DecisionTreeSetup(
        SDT.Classifier,
        SDT.Renyi(q);
        min_samples_leaf=1,
        min_samples_split=2,
        min_purity_increase=0.0
    )
    local sdt = SDT.SoleDecisionTree(d, X_train, y_train; vnames)
    local sdt_preds = classlabels[SDT.apply(sdt, X_test)]
    local sdt_accuracy = mean(sdt_preds .== y_test)
    println("Renyi($q) accuracy: ", sdt_accuracy)
end

# ---------------------------------------------------------------------------- #
#                                  pima test                                   #
# ---------------------------------------------------------------------------- #
@show "Pima"
pima_df = dataset("MASS", "Pima.tr")
y = String.(pima_df.Type)
Xdf = select(pima_df, Not(:Type))
X = Matrix{Float64}(Xdf)
vnames = String.(names(Xdf))

classlabels = sort(unique(y))  # matches SDT's sorted label encoding
X_train, y_train, X_test, y_test = holdout(X, y)

dt_acc = dt_accuracy(
    X_train, y_train, X_test, y_test;
    min_samples_leaf=5,
    min_samples_split=20,
    min_purity_increase=0.01
)
println("DecisionTree.jl accuracy: ", dt_acc)

d = SDT.DecisionTreeSetup(
    SDT.Classifier,
    SDT.Entropy;
    min_samples_leaf=5,
    min_samples_split=20,
    min_purity_increase=0.01
)
sdt = SDT.SoleDecisionTree(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("Entropy accuracy: ", sdt_accuracy)

d = SDT.DecisionTreeSetup(
    SDT.Classifier,
    SDT.Gini;
    min_samples_leaf=5,
    min_samples_split=20,
    min_purity_increase=0.01
)
sdt = SDT.SoleDecisionTree(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("Gini accuracy: ", sdt_accuracy)

d = SDT.DecisionTreeSetup(
    SDT.Classifier,
    SDT.DKM;
    min_samples_leaf=5,
    min_samples_split=20,
    min_purity_increase=0.01
)
sdt = SDT.SoleDecisionTree(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("DKM accuracy: ", sdt_accuracy)

d = SDT.DecisionTreeSetup(
    SDT.Classifier,
    SDT.Twoing;
    min_samples_leaf=5,
    min_samples_split=20,
    min_purity_increase=0.01
)
sdt = SDT.SoleDecisionTree(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("Twoing accuracy: ", sdt_accuracy)

d = SDT.DecisionTreeSetup(
    SDT.Classifier,
    SDT.Hellinger;
    min_samples_leaf=5,
    min_samples_split=20,
    min_purity_increase=0.01
)
sdt = SDT.SoleDecisionTree(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("Hellinger accuracy: ", sdt_accuracy)

qvec =[1.2, 1.5, 1.8, 2.0, 2.5]
for q in qvec
    local d = SDT.DecisionTreeSetup(
        SDT.Classifier,
        SDT.Tsallis(q);
        min_samples_leaf=1,
        min_samples_split=2,
        min_purity_increase=0.0
    )
    local sdt = SDT.SoleDecisionTree(d, X_train, y_train; vnames)
    local sdt_preds = classlabels[SDT.apply(sdt, X_test)]
    local sdt_accuracy = mean(sdt_preds .== y_test)
    println("Tsallis($q) accuracy: ", sdt_accuracy)
end

qvec =[2.0, 2.5, 3.0, 4.0, 5.0]
for q in qvec
    local d = SDT.DecisionTreeSetup(
        SDT.Classifier,
        SDT.Renyi(q);
        min_samples_leaf=1,
        min_samples_split=2,
        min_purity_increase=0.0
    )
    local sdt = SDT.SoleDecisionTree(d, X_train, y_train; vnames)
    local sdt_preds = classlabels[SDT.apply(sdt, X_test)]
    local sdt_accuracy = mean(sdt_preds .== y_test)
    println("Renyi($q) accuracy: ", sdt_accuracy)
end
