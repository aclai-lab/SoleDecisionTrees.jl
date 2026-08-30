using Test

using SoleDecisionTrees
const SDT = SoleDecisionTrees

using SoleXplorer
const SX = SoleXplorer

using BenchmarkTools
using RDatasets
using DataFrames
using Random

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

d = SDT.DecisionTreeConfig(
    SDT.Classifier,
    Entropy;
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
    Gini;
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
    DKM;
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
    Twoing;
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
    Hellinger;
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
        Tsallis;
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
        Renyi;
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
    Entropy;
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
    Gini;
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
    DKM;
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
    Twoing;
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
    Hellinger;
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
        Tsallis;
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
        Renyi;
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
    Entropy;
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
    Gini;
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
    DKM;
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
    Twoing;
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
    Hellinger;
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
        Tsallis;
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
        Renyi;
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
    Entropy;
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
    Gini;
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
    DKM;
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
    Twoing;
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
    Hellinger;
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
        Tsallis;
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
        Renyi;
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
    Entropy;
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
    Gini;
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
    DKM;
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
    Twoing;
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
    Hellinger;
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
        Tsallis;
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
        Renyi;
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
    Entropy;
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
    Gini;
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
    DKM;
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
    Twoing;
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
    Hellinger;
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
        Tsallis;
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
        Renyi;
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
