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
include("decisiontrees/structs.jl")

end
