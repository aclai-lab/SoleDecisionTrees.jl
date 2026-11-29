module SoleDecisionTrees

using SoleModels: Label, CLabel, RLabel, Atom, ConstantModel,
    VariableValue, ScalarCondition, outcome

using Graphs
using MetaGraphsNext

using StatsBase: countmap

using CategoricalArrays
using DataFrames

# ---------------------------------------------------------------------------------------- #
#                                         types                                            #
# ---------------------------------------------------------------------------------------- #
const TestOperator = (<)

abstract type AbstractConfig end

abstract type AbstractMethod end
abstract type Classifier <: AbstractMethod end
abstract type Regressor <: AbstractMethod end

abstract type AbstractLoss end
abstract type ClassificationLoss <: AbstractLoss end
abstract type RegressionLoss <: AbstractLoss end

abstract type AbstractSoleStruct end
abstract type AbstractSoleModel end

include("utils/sort.jl")

# ---------------------------------------------------------------------------------------- #
#                                    data structures                                       #
# ---------------------------------------------------------------------------------------- #
export DecisionGraph
include("graph.jl")

export Gini, Entropy, DKM, Twoing, Hellinger, Tsallis, Renyi,
    Anova, FriedmanMSE, Poisson, Gamma, Tweedie
include("loss/interface.jl")

export DecisionTreeSetup, Classifier, Regressor
include("decisiontree/setup.jl")
include("decisiontree/node.jl")
include("decisiontree/buffer.jl")

include("loss/classification.jl")
include("loss/regression.jl")

# ---------------------------------------------------------------------------------------- #
#                                        includes                                          #
# ---------------------------------------------------------------------------------------- #
export SoleDecisionTree, apply
include("decisiontree/split_classification.jl")
include("decisiontree/split_regression.jl")
include("decisiontree/soledecisiontree.jl")
include("decisiontree/apply.jl")

end
