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
abstract type AbstractConfig end
abstract type LossFunction end

const Float = Union{Float32,Float64}

export ZeroOne, Gini, Entropy
export Anova
include("utils/loss_functions.jl")

# ---------------------------------------------------------------------------- #
#                                  includes                                    #
# ---------------------------------------------------------------------------- #
# include("utils/hypergeometric.jl")
# include("utils/sort.jl")
# include("utils/split_structs.jl")

export DecisionTreeClassifier, DecisionTreeRegressor
include("decisiontrees/config.jl")
include("decisiontrees/buffer_structs.jl")

export fit
include("decisiontrees/fit.jl")

end
