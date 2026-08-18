module SoleDecisionTrees

using SoleModels: Label, CLabel, RLabel

# using StatsBase: counts
# using LinearAlgebra: I, dot

using CategoricalArrays
using DataFrames
using Random

# ---------------------------------------------------------------------------- #
#                                   types                                      #
# ---------------------------------------------------------------------------- #
abstract type AbstractConfig end

abstract type AbstractMethod end
abstract type Classifier <: AbstractMethod end
abstract type Regressor <: AbstractMethod end

const Float = Union{Float32,Float64}

const Left, Right = false, true
const Direction = Dict(
    false => -1,
    true => 1
)
const AvailLossClassifier = [:entropy, :gini]
const Imp = Dict(
    :gini => (p) -> p * (1.0 - p),
    :entropy => (p) -> p == 0 ? 0.0 : -p * log(p)
)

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
