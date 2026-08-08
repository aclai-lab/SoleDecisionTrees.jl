module SoleDecisionTrees

using SoleModels: Label, CLabel, RLabel

using StatsBase: counts
using LinearAlgebra: I

using CategoricalArrays
using DataFrames
using Random

# ---------------------------------------------------------------------------- #
#                                   types                                      #
# ---------------------------------------------------------------------------- #
abstract type AbstractConfig end

# temporary working buffers used while evaluating a split candidate for a node
# abstract type AbstractSplit end
# abstract type LossFunction end

const Float = Union{Float32,Float64}

# ---------------------------------------------------------------------------- #
#                                  includes                                    #
# ---------------------------------------------------------------------------- #
# include("utils/hypergeometric.jl")
# include("utils/sort.jl")
# include("utils/split_structs.jl")

export DecisionTreeClassifier, DecisionTreeRegressor
# export get_loss_function, get_max_depth, get_min_samples_leaf,
#     get_min_samples_split, get_min_purity_increase, get_n_subfeatures,
#     get_balanced_weights, get_rng
include("decisiontrees/config.jl")

include("decisiontrees/init.jl")

export fit
include("decisiontrees/fit.jl")

end
