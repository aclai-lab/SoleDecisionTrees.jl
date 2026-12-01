using Test
using SoleDecisionTrees
const SDT = SoleDecisionTrees

using Random
using RDatasets
using DataFrames
using CategoricalArrays

# ---------------------------------------------------------------------------------------- #
#                                          data                                            #
# ---------------------------------------------------------------------------------------- #
iris_df = dataset("datasets", "iris")
# unbalanced on purpose
y_iris = iris_df.Species[1:125]
X_iris = select(iris_df, Not(:Species))[1:125,:]

setup = DecisionTreeSetup(
    Classifier;
    max_features=Sqrt,
    balance_weights=SubSamples)

dt = SoleDecisionTree(setup, X_iris, y_iris)

setup = RandomForestSetup(
    Classifier;
    ntrees=5,
    max_features=Sqrt,
    frac_samples=0.6,
    balance_weights=Classes)

rf = SoleRandomForest(setup, X_iris, y_iris)

rf = SoleRandomForest(
    Classifier,
    X_iris,
    y_iris;
    ntrees=5,
    max_features=Sqrt,
    frac_samples=0.6,
    balance_weights=Classes
)
