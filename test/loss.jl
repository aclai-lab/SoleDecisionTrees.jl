using Test

using SoleDecisionTrees
const SDT = SoleDecisionTrees

using SoleXplorer
const SX = SoleXplorer

using BenchmarkTools
using RDatasets
using DataFrames
using Random

using FakeDecisions
const FK = FakeDecisions

# ---------------------------------------------------------------------------- #
#                                config test                                   #
# ---------------------------------------------------------------------------- #
@info "loss functions parameters"
d = SDT.DecisionTreeConfig(SDT.Classifier;)
@test d isa SDT.DecisionTreeConfig{SDT.Entropy}

d = SDT.DecisionTreeConfig(SDT.Classifier, SDT.Entropy)
@test d isa SDT.DecisionTreeConfig{SDT.Entropy}

d = SDT.DecisionTreeConfig(SDT.Classifier, SDT.Gini)
@test d isa SDT.DecisionTreeConfig{SDT.Gini}

d = SDT.DecisionTreeConfig(SDT.Classifier, SDT.DKM)
@test d isa SDT.DecisionTreeConfig{SDT.DKM}

d = SDT.DecisionTreeConfig(SDT.Classifier, SDT.Twoing)
@test d isa SDT.DecisionTreeConfig{SDT.Twoing}

d = SDT.DecisionTreeConfig(SDT.Classifier, SDT.Hellinger)
@test d isa SDT.DecisionTreeConfig{SDT.Hellinger}

d = SDT.DecisionTreeConfig(SDT.Classifier, SDT.Tsallis)
@test d isa SDT.DecisionTreeConfig{SDT.Tsallis{2.5f0}}
d = SDT.DecisionTreeConfig(SDT.Classifier, SDT.Tsallis(1.0))
@test d isa SDT.DecisionTreeConfig{SDT.Tsallis{1.0f0}}

d = SDT.DecisionTreeConfig(SDT.Classifier, SDT.Renyi)
@test d isa SDT.DecisionTreeConfig{SDT.Renyi{2.5f0}}
d = SDT.DecisionTreeConfig(SDT.Classifier, SDT.Renyi(1.0))
@test d isa SDT.DecisionTreeConfig{SDT.Renyi{1.0f0}}

d = SDT.DecisionTreeConfig(SDT.Classifier, SDT.Tweedie)
@test d isa SDT.DecisionTreeConfig{SDT.Tweedie{1.5f0}}
d = SDT.DecisionTreeConfig(SDT.Classifier, SDT.Tweedie(1.0))
@test d isa SDT.DecisionTreeConfig{SDT.Tweedie{1.0f0}}

@info "DecisionTree settings"
# ---------------------------------------------------------------------------- #
#                                 iris test                                    #
# ---------------------------------------------------------------------------- #
@show "Iris"
iris_df = dataset("datasets", "iris")
y = String.(iris_df.Species)
Xdf = select(iris_df, Not(:Species))
X = Matrix(Xdf)
vnames = String.(names(Xdf))

dt = SX.setup_dataset(
    X, y;
    model=SX.DecisionTreeClassifier(),
    norm=MinMax,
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
w = ones(Float32, length(y_train))

d = SDT.DecisionTreeConfig(
    SDT.Classifier,
    SDT.Entropy;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)
sdt = SDT.fit(d, X_train, y_train; w, vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("Entropy accuracy: ", sdt_accuracy)
d_fk = FK.DecisionTree(
    FK.Classifier,
    FK.Entropy;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)
fk = FK.fit(d_fk, X_train, y_train; vnames)
fk_preds = classlabels[FK.apply(fk, X_test)]
fk_accuracy = mean(fk_preds .== y_test)
println("FK Entropy accuracy: ", fk_accuracy)

d = SDT.DecisionTreeConfig(
    SDT.Classifier,
    SDT.Gini;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)
sdt = SDT.fit(d, X_train, y_train; w, vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("Gini accuracy: ", sdt_accuracy)
d_fk = FK.DecisionTree(
    FK.Classifier,
    FK.Gini;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)
fk = FK.fit(d_fk, X_train, y_train; w, vnames)
fk_preds = classlabels[FK.apply(fk, X_test)]
fk_accuracy = mean(fk_preds .== y_test)
println("FK Gini accuracy: ", fk_accuracy)

# d = SDT.DecisionTreeConfig(
#     SDT.Classifier,
#     SDT.DKM;
#     min_samples_leaf=1,
#     min_samples_split=2,
#     min_purity_increase=0.0
# )
# sdt = SDT.fit(d, X_train, y_train; vnames)
# sdt_preds = classlabels[SDT.apply(sdt, X_test)]
# sdt_accuracy = mean(sdt_preds .== y_test)
# println("DKM accuracy: ", sdt_accuracy)
# d_fk = FK.DecisionTree(
#     FK.Classifier,
#     FK.DKM;
#     min_samples_leaf=1,
#     min_samples_split=2,
#     min_purity_increase=0.0
# )
# fk = FK.fit(d_fk, X_train, y_train; vnames)
# fk_preds = classlabels[FK.apply(fk, X_test)]
# fk_accuracy = mean(fk_preds .== y_test)
# println("FK DKM accuracy: ", fk_accuracy)

d = SDT.DecisionTreeConfig(
    SDT.Classifier,
    SDT.Twoing;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)
sdt = SDT.fit(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("Twoing accuracy: ", sdt_accuracy)
d_fk = FK.DecisionTree(
    FK.Classifier,
    FK.Twoing;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)
fk = FK.fit(d_fk, X_train, y_train; vnames)
fk_preds = classlabels[FK.apply(fk, X_test)]
fk_accuracy = mean(fk_preds .== y_test)
println("FK Twoing accuracy: ", fk_accuracy)

# d = SDT.DecisionTreeConfig(
#     SDT.Classifier,
#     SDT.Hellinger;
#     min_samples_leaf=1,
#     min_samples_split=2,
#     min_purity_increase=0.0
# )
# sdt = SDT.fit(d, X_train, y_train; vnames)
# sdt_preds = classlabels[SDT.apply(sdt, X_test)]
# sdt_accuracy = mean(sdt_preds .== y_test)
# println("Hellinger accuracy: ", sdt_accuracy)
# d_fk = FK.DecisionTree(
#     FK.Classifier,
#     FK.Hellinger;
#     min_samples_leaf=1,
#     min_samples_split=2,
#     min_purity_increase=0.0
# )
# fk = FK.fit(d_fk, X_train, y_train; vnames)
# fk_preds = classlabels[FK.apply(fk, X_test)]
# fk_accuracy = mean(fk_preds .== y_test)
# println("FK Hellinger accuracy: ", fk_accuracy)

qvec =[1.2, 1.5, 1.8, 2.0, 2.5]
for q in qvec
    local d = SDT.DecisionTreeConfig(
        SDT.Classifier,
        SDT.Tsallis(q);
        min_samples_leaf=1,
        min_samples_split=2,
        min_purity_increase=0.0
    )
    local sdt = SDT.fit(d, X_train, y_train; vnames)
    local sdt_preds = classlabels[SDT.apply(sdt, X_test)]
    local sdt_accuracy = mean(sdt_preds .== y_test)
    println("Tsallis($q) accuracy: ", sdt_accuracy)
end

qvec =[2.0, 2.5, 3.0, 4.0, 5.0]
for q in qvec
    local d = SDT.DecisionTreeConfig(
        SDT.Classifier,
        SDT.Renyi(q);
        min_samples_leaf=1,
        min_samples_split=2,
        min_purity_increase=0.0
    )
    local sdt = SDT.fit(d, X_train, y_train; vnames)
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
X = Matrix(Xdf)
vnames = String.(names(Xdf))

dt = SX.setup_dataset(
    X, y;
    model=SX.DecisionTreeClassifier(),
    norm=MinMax,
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

d = SDT.DecisionTreeConfig(
    SDT.Classifier,
    SDT.Entropy;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)
sdt = SDT.fit(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("Entropy accuracy: ", sdt_accuracy)
d_fk = FK.DecisionTree(
    FK.Classifier,
    FK.Entropy;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)
fk = FK.fit(d_fk, X_train, y_train; vnames)
fk_preds = classlabels[FK.apply(fk, X_test)]
fk_accuracy = mean(fk_preds .== y_test)
println("FK Entropy accuracy: ", fk_accuracy)

d = SDT.DecisionTreeConfig(
    SDT.Classifier,
    SDT.Gini;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)
sdt = SDT.fit(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("Gini accuracy: ", sdt_accuracy)

d = SDT.DecisionTreeConfig(
    SDT.Classifier,
    SDT.DKM;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)
sdt = SDT.fit(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("DKM accuracy: ", sdt_accuracy)

d = SDT.DecisionTreeConfig(
    SDT.Classifier,
    SDT.Twoing;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)
sdt = SDT.fit(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("Twoing accuracy: ", sdt_accuracy)

d = SDT.DecisionTreeConfig(
    SDT.Classifier,
    SDT.Hellinger;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)
sdt = SDT.fit(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("Hellinger accuracy: ", sdt_accuracy)

qvec =[1.2, 1.5, 1.8, 2.0, 2.5]
for q in qvec
    local d = SDT.DecisionTreeConfig(
        SDT.Classifier,
        SDT.Tsallis(q);
        min_samples_leaf=1,
        min_samples_split=2,
        min_purity_increase=0.0
    )
    local sdt = SDT.fit(d, X_train, y_train; vnames)
    local sdt_preds = classlabels[SDT.apply(sdt, X_test)]
    local sdt_accuracy = mean(sdt_preds .== y_test)
    println("Tsallis($q) accuracy: ", sdt_accuracy)
end

qvec =[2.0, 2.5, 3.0, 4.0, 5.0]
for q in qvec
    local d = SDT.DecisionTreeConfig(
        SDT.Classifier,
        SDT.Renyi(q);
        min_samples_leaf=1,
        min_samples_split=2,
        min_purity_increase=0.0
    )
    local sdt = SDT.fit(d, X_train, y_train; vnames)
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
X = Matrix(Xdf)
vnames = String.(names(Xdf))

dt = SX.setup_dataset(
    X, y;
    model=SX.DecisionTreeClassifier(),
    norm=MinMax,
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

d = SDT.DecisionTreeConfig(
    SDT.Classifier,
    SDT.Entropy;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)
sdt = SDT.fit(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("Entropy accuracy: ", sdt_accuracy)

d = SDT.DecisionTreeConfig(
    SDT.Classifier,
    SDT.Gini;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)
sdt = SDT.fit(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("Gini accuracy: ", sdt_accuracy)

d = SDT.DecisionTreeConfig(
    SDT.Classifier,
    SDT.DKM;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)
sdt = SDT.fit(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("DKM accuracy: ", sdt_accuracy)

d = SDT.DecisionTreeConfig(
    SDT.Classifier,
    SDT.Twoing;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)
sdt = SDT.fit(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("Twoing accuracy: ", sdt_accuracy)

d = SDT.DecisionTreeConfig(
    SDT.Classifier,
    SDT.Hellinger;
    min_samples_leaf=1,
    min_samples_split=2,
    min_purity_increase=0.0
)
sdt = SDT.fit(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("Hellinger accuracy: ", sdt_accuracy)

qvec =[1.2, 1.5, 1.8, 2.0, 2.5]
for q in qvec
    local d = SDT.DecisionTreeConfig(
        SDT.Classifier,
        SDT.Tsallis(q);
        min_samples_leaf=1,
        min_samples_split=2,
        min_purity_increase=0.0
    )
    local sdt = SDT.fit(d, X_train, y_train; vnames)
    local sdt_preds = classlabels[SDT.apply(sdt, X_test)]
    local sdt_accuracy = mean(sdt_preds .== y_test)
    println("Tsallis($q) accuracy: ", sdt_accuracy)
end

qvec =[2.0, 2.5, 3.0, 4.0, 5.0]
for q in qvec
    local d = SDT.DecisionTreeConfig(
        SDT.Classifier,
        SDT.Renyi(q);
        min_samples_leaf=1,
        min_samples_split=2,
        min_purity_increase=0.0
    )
    local sdt = SDT.fit(d, X_train, y_train; vnames)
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
X = Matrix(Xdf)
vnames = String.(names(Xdf))

dt = SX.setup_dataset(
    X, y;
    model=SX.DecisionTreeClassifier(),
    norm=MinMax,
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

d = SDT.DecisionTreeConfig(
    SDT.Classifier,
    SDT.Entropy;
    min_samples_leaf=5,
    min_samples_split=20,
    min_purity_increase=0.01
)
sdt = SDT.fit(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("Entropy accuracy: ", sdt_accuracy)

d = SDT.DecisionTreeConfig(
    SDT.Classifier,
    SDT.Gini;
    min_samples_leaf=5,
    min_samples_split=20,
    min_purity_increase=0.01
)
sdt = SDT.fit(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("Gini accuracy: ", sdt_accuracy)

d = SDT.DecisionTreeConfig(
    SDT.Classifier,
    SDT.DKM;
    min_samples_leaf=5,
    min_samples_split=20,
    min_purity_increase=0.01
)
sdt = SDT.fit(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("DKM accuracy: ", sdt_accuracy)

d = SDT.DecisionTreeConfig(
    SDT.Classifier,
    SDT.Twoing;
    min_samples_leaf=5,
    min_samples_split=20,
    min_purity_increase=0.01
)
sdt = SDT.fit(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("Twoing accuracy: ", sdt_accuracy)

d = SDT.DecisionTreeConfig(
    SDT.Classifier,
    SDT.Hellinger;
    min_samples_leaf=5,
    min_samples_split=20,
    min_purity_increase=0.01
)
sdt = SDT.fit(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("Hellinger accuracy: ", sdt_accuracy)

qvec =[1.2, 1.5, 1.8, 2.0, 2.5]
for q in qvec
    local d = SDT.DecisionTreeConfig(
        SDT.Classifier,
        SDT.Tsallis(q);
        min_samples_leaf=1,
        min_samples_split=2,
        min_purity_increase=0.0,
        q
    )
    local sdt = SDT.fit(d, X_train, y_train; vnames)
    local sdt_preds = classlabels[SDT.apply(sdt, X_test)]
    local sdt_accuracy = mean(sdt_preds .== y_test)
    println("Tsallis($q) accuracy: ", sdt_accuracy)
end

qvec =[2.0, 2.5, 3.0, 4.0, 5.0]
for q in qvec
    local d = SDT.DecisionTreeConfig(
        SDT.Classifier,
        SDT.Renyi(q);
        min_samples_leaf=1,
        min_samples_split=2,
        min_purity_increase=0.0,
        q
    )
    local sdt = SDT.fit(d, X_train, y_train; vnames)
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
X = Matrix(Xdf)
vnames = String.(names(Xdf))

dt = SX.setup_dataset(
    X, y;
    model=SX.DecisionTreeClassifier(),
    norm=MinMax,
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

d = SDT.DecisionTreeConfig(
    SDT.Classifier,
    SDT.Entropy;
    min_samples_leaf=5,
    min_samples_split=20,
    min_purity_increase=0.01
)
sdt = SDT.fit(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("Entropy accuracy: ", sdt_accuracy)

d = SDT.DecisionTreeConfig(
    SDT.Classifier,
    SDT.Gini;
    min_samples_leaf=5,
    min_samples_split=20,
    min_purity_increase=0.01
)
sdt = SDT.fit(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("Gini accuracy: ", sdt_accuracy)

d = SDT.DecisionTreeConfig(
    SDT.Classifier,
    SDT.DKM;
    min_samples_leaf=5,
    min_samples_split=20,
    min_purity_increase=0.01
)
sdt = SDT.fit(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("DKM accuracy: ", sdt_accuracy)

d = SDT.DecisionTreeConfig(
    SDT.Classifier,
    SDT.Twoing;
    min_samples_leaf=5,
    min_samples_split=20,
    min_purity_increase=0.01
)
sdt = SDT.fit(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("Twoing accuracy: ", sdt_accuracy)

d = SDT.DecisionTreeConfig(
    SDT.Classifier,
    SDT.Hellinger;
    min_samples_leaf=5,
    min_samples_split=20,
    min_purity_increase=0.01
)
sdt = SDT.fit(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("Hellinger accuracy: ", sdt_accuracy)

qvec =[1.2, 1.5, 1.8, 2.0, 2.5]
for q in qvec
    local d = SDT.DecisionTreeConfig(
        SDT.Classifier,
        SDT.Tsallis(q);
        min_samples_leaf=1,
        min_samples_split=2,
        min_purity_increase=0.0,
        q
    )
    local sdt = SDT.fit(d, X_train, y_train; vnames)
    local sdt_preds = classlabels[SDT.apply(sdt, X_test)]
    local sdt_accuracy = mean(sdt_preds .== y_test)
    println("Tsallis($q) accuracy: ", sdt_accuracy)
end

qvec =[2.0, 2.5, 3.0, 4.0, 5.0]
for q in qvec
    local d = SDT.DecisionTreeConfig(
        SDT.Classifier,
        SDT.Renyi(q);
        min_samples_leaf=1,
        min_samples_split=2,
        min_purity_increase=0.0,
        q
    )
    local sdt = SDT.fit(d, X_train, y_train; vnames)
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
X = Matrix(Xdf)
vnames = String.(names(Xdf))

dt = SX.setup_dataset(
    X, y;
    model=SX.DecisionTreeClassifier(),
    norm=MinMax,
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

d = SDT.DecisionTreeConfig(
    SDT.Classifier,
    SDT.Entropy;
    min_samples_leaf=5,
    min_samples_split=20,
    min_purity_increase=0.01
)
sdt = SDT.fit(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("Entropy accuracy: ", sdt_accuracy)

d = SDT.DecisionTreeConfig(
    SDT.Classifier,
    SDT.Gini;
    min_samples_leaf=5,
    min_samples_split=20,
    min_purity_increase=0.01
)
sdt = SDT.fit(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("Gini accuracy: ", sdt_accuracy)

d = SDT.DecisionTreeConfig(
    SDT.Classifier,
    SDT.DKM;
    min_samples_leaf=5,
    min_samples_split=20,
    min_purity_increase=0.01
)
sdt = SDT.fit(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("DKM accuracy: ", sdt_accuracy)

d = SDT.DecisionTreeConfig(
    SDT.Classifier,
    SDT.Twoing;
    min_samples_leaf=5,
    min_samples_split=20,
    min_purity_increase=0.01
)
sdt = SDT.fit(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("Twoing accuracy: ", sdt_accuracy)

d = SDT.DecisionTreeConfig(
    SDT.Classifier,
    SDT.Hellinger;
    min_samples_leaf=5,
    min_samples_split=20,
    min_purity_increase=0.01
)
sdt = SDT.fit(d, X_train, y_train; vnames)
sdt_preds = classlabels[SDT.apply(sdt, X_test)]
sdt_accuracy = mean(sdt_preds .== y_test)
println("Hellinger accuracy: ", sdt_accuracy)

qvec =[1.2, 1.5, 1.8, 2.0, 2.5]
for q in qvec
    local d = SDT.DecisionTreeConfig(
        SDT.Classifier,
        SDT.Tsallis(q);
        min_samples_leaf=1,
        min_samples_split=2,
        min_purity_increase=0.0,
        q
    )
    local sdt = SDT.fit(d, X_train, y_train; vnames)
    local sdt_preds = classlabels[SDT.apply(sdt, X_test)]
    local sdt_accuracy = mean(sdt_preds .== y_test)
    println("Tsallis($q) accuracy: ", sdt_accuracy)
end

qvec =[2.0, 2.5, 3.0, 4.0, 5.0]
for q in qvec
    local d = SDT.DecisionTreeConfig(
        SDT.Classifier,
        SDT.Renyi(q);
        min_samples_leaf=1,
        min_samples_split=2,
        min_purity_increase=0.0,
        q
    )
    local sdt = SDT.fit(d, X_train, y_train; vnames)
    local sdt_preds = classlabels[SDT.apply(sdt, X_test)]
    local sdt_accuracy = mean(sdt_preds .== y_test)
    println("Renyi($q) accuracy: ", sdt_accuracy)
end
