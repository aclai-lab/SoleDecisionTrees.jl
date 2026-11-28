module SoleDecisionTrees

using SoleModels: Label, CLabel, RLabel, Atom, ConstantModel,
    VariableValue, ScalarCondition, outcome

using LinearAlgebra: BLAS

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
include("decisiontrees/setup.jl")
include("decisiontrees/node.jl")
include("decisiontrees/buffer.jl")

include("loss/classification.jl")
include("loss/regression.jl")

# ---------------------------------------------------------------------------------------- #
#                                        includes                                          #
# ---------------------------------------------------------------------------------------- #
export SoleDecisionTree, apply
include("decisiontrees/split_classification.jl")
include("decisiontrees/split_regression.jl")
include("decisiontrees/soledecisiontree.jl")
include("decisiontrees/apply.jl")

end
