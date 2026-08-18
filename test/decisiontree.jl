using Test
using SoleDecisionTrees
const SDT = SoleDecisionTrees

using DataFrames, CategoricalArrays
using Random

using RDatasets
iris_df = dataset("datasets", "iris")
y = iris_df.Species
Xdf = select(iris_df, Not(:Species))

config_1 = DecisionTreeClassifier()
@test config_1 isa SDT.DecisionTreeClassifier{UInt32,Entropy}
@test config_1.max_depth == 30

config_2 = DecisionTreeClassifier(Gini; resolution=UInt16)
@test config_2 isa SDT.DecisionTreeClassifier{UInt16,Gini}

config_3 = DecisionTreeRegressor()
@test config_3 isa SDT.DecisionTreeRegressor{Float32,Anova}
@test config_3.max_depth == 30


