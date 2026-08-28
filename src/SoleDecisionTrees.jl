module SoleDecisionTrees

using SoleModels: Label, CLabel, RLabel, Atom, ConstantModel,
    VariableValue, ScalarCondition, outcome

using Graphs
using MetaGraphsNext

using StatsBase: countmap

using CategoricalArrays
using DataFrames

# ---------------------------------------------------------------------------- #
#                                   types                                      #
# ---------------------------------------------------------------------------- #
const TestOperator = (<)

abstract type AbstractConfig end

abstract type AbstractMethod end
abstract type Classifier <: AbstractMethod end
abstract type Regressor <: AbstractMethod end

export ZeroOne, Gini, Entropy, Anova
include("loss/interface.jl")
include("loss/classification.jl")
include("loss/regression.jl")

include("utils/sort.jl")

# ---------------------------------------------------------------------------- #
#                              data structures                                 #
# ---------------------------------------------------------------------------- #
export DecisionGraph
include("graph.jl")

export DecisionTreeConfig, Classifier, Regressor
include("decisiontrees/config.jl")
include("decisiontrees/buffer.jl")
include("decisiontrees/node.jl")

# ---------------------------------------------------------------------------- #
#                                  includes                                    #
# ---------------------------------------------------------------------------- #
export fit, apply
include("decisiontrees/split.jl")
include("decisiontrees/fit.jl")
include("decisiontrees/apply.jl")

end
