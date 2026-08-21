module SoleDecisionTrees

using SoleModels: Label, CLabel, RLabel, Atom, ConstantModel,
    VariableValue, ScalarCondition

using Graphs
using MetaGraphsNext

using StatsBase: countmap
# using LinearAlgebra: I, dot

using CategoricalArrays
using DataFrames
using Random

# ---------------------------------------------------------------------------- #
#                                   types                                      #
# ---------------------------------------------------------------------------- #
const Float = Union{Float32,Float64}
const TestOperator = (<)

abstract type AbstractConfig end

abstract type AbstractMethod end
abstract type Classifier <: AbstractMethod end
abstract type Regressor <: AbstractMethod end

abstract type LossFunction end

export ZeroOne, Gini, Entropy, Anova
include("utils/loss.jl")

abstract type AbstractNode end

include("utils/sort.jl")

# ---------------------------------------------------------------------------- #
#                              data structures                                 #
# ---------------------------------------------------------------------------- #
export DecisionGraph
include("graph.jl")

export DecisionTree, Classifier, Regressor
include("decisiontrees/config.jl")
include("decisiontrees/treedata.jl")
include("decisiontrees/buffer.jl")
include("decisiontrees/node.jl")

# ---------------------------------------------------------------------------- #
#                                  includes                                    #
# ---------------------------------------------------------------------------- #
# include("utils/hypergeometric.jl")
# include("utils/sort.jl")
# include("utils/split_structs.jl")

export fit
include("decisiontrees/split.jl")
include("decisiontrees/fit.jl")

end
