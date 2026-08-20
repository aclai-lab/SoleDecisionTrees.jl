module SoleDecisionTrees

using SoleModels: Label, CLabel, RLabel

using StatsBase: countmap
# using LinearAlgebra: I, dot

using CategoricalArrays
using DataFrames
using Random

# ---------------------------------------------------------------------------- #
#                                   types                                      #
# ---------------------------------------------------------------------------- #
const Float = Union{Float32,Float64}

abstract type AbstractConfig end

abstract type AbstractMethod end
abstract type Classifier <: AbstractMethod end
abstract type Regressor <: AbstractMethod end

abstract type LossFunction end

export ZeroOne, Gini, Entropy
export Anova
include("utils/loss_functions.jl")

# ---------------------------------------------------------------------------- #
#                              data structures                                 #
# ---------------------------------------------------------------------------- #
export DecisionTree, Classifier, Regressor
include("decisiontrees/config.jl")
include("decisiontrees/treedata.jl")
include("decisiontrees/buffer_struct.jl")

# ---------------------------------------------------------------------------- #
#                                  includes                                    #
# ---------------------------------------------------------------------------- #
# include("utils/hypergeometric.jl")
# include("utils/sort.jl")
# include("utils/split_structs.jl")

export fit
include("decisiontrees/fit.jl")

end
