using Test
using SoleDecisionTrees
const SDT = SoleDecisionTrees

using DataFrames, CategoricalArrays
using Random

# using RDatasets
# iris_df = dataset("datasets", "iris")
# y = iris_df.Species
# Xdf = select(iris_df, Not(:Species))

using MLJ
Xc, yc = @load_iris
Xc = DataFrame(Xc)
Xr, yr = @load_boston
Xr = DataFrame(Xr)

config_class1 = DecisionTreeClassifier(cross_val=0)
@test config_class1 isa SDT.DecisionTree{SDT.Classifier,UInt16}
@test config_class1.cross_val == 0

config_class2 = DecisionTreeClassifier(loss=:entropy, cross_val=0)
@test config_class2 isa SDT.DecisionTree{SDT.Classifier,UInt16}
@test config_class2.loss == :entropy
@test config_class2.cross_val == 0

config_class3 = DecisionTreeRegressor(cross_val=0)
@test config_class3 isa SDT.DecisionTree{SDT.Regressor,UInt16}
@test config_class3.cross_val == 0

config_class4 = DecisionTreeClassifier(uint_type=UInt32)
@test config_class4 isa SDT.DecisionTree{SDT.Classifier,UInt32}
@test config_class4.cross_val == 10

SDT.fit(config_class1, Xc, yc)
SDT.fit(config_class2, Xc, yc)
SDT.fit(config_class3, Xr, yr)
SDT.fit(config_class4, Xc, yc)
