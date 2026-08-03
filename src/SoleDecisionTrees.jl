module SoleDecisionTrees

using Random

# ---------------------------------------------------------------------------- #
#                                   types                                      #
# ---------------------------------------------------------------------------- #
abstract type AbstractConfig end
abstract type LossFunction end

const Float = Union{Float32,Float64}

# ---------------------------------------------------------------------------- #
#                                  includes                                    #
# ---------------------------------------------------------------------------- #
include("utils/hypergeometric.jl")
include("utils/sort.jl")

export DecisionTreeClassifier
export get_loss_function, get_max_depth, get_min_samples_leaf,
    get_min_samples_split, get_min_purity_increase, get_n_subfeatures,
    get_balanced_weights, get_rng
include("decisiontrees/structs.jl")

end
