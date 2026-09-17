module SoleDecisionTrees

using SoleModels: Label, CLabel, RLabel, Atom, ConstantModel,
    VariableValue, ScalarCondition, outcome

using Graphs
using MetaGraphsNext

using StatsBase: countmap

using CategoricalArrays
using DataFrames

using Satisfiability: Z3, sat!, @satvariable, BoolExpr, ∨, ∧, ¬, value

# ---------------------------------------------------------------------------- #
#                                   types                                      #
# ---------------------------------------------------------------------------- #
const TestOperator = (<)

abstract type AbstractConfig end

abstract type AbstractMethod end
abstract type Classifier <: AbstractMethod end
abstract type Regressor <: AbstractMethod end

abstract type AbstractLoss end
abstract type ClassificationLoss <: AbstractLoss end
abstract type RegressionLoss <: AbstractLoss end

include("utils/sort.jl")

# ---------------------------------------------------------------------------- #
#                              data structures                                 #
# ---------------------------------------------------------------------------- #
export DecisionGraph
include("graph.jl")

export DecisionTreeConfig, Classifier, Regressor
include("decisiontrees/config.jl")
include("decisiontrees/node.jl")
include("decisiontrees/buffer.jl")

export Gini, Entropy, DKM, Twoing, Hellinger, Tsallis, Renyi,
    Anova, FriedmanMSE, Poisson, Gamma, Tweedie
include("loss/interface.jl")
include("loss/classification.jl")
include("loss/regression.jl")

# ---------------------------------------------------------------------------- #
#                                  includes                                    #
# ---------------------------------------------------------------------------- #
export fit, apply
include("decisiontrees/split_classification.jl")
include("decisiontrees/split_regression.jl")
include("decisiontrees/fit.jl")
include("decisiontrees/apply.jl")

# ---------------------------------------------------------------------------- #
#                        SAT-based decision tree learning                      #
# ---------------------------------------------------------------------------- #
# a second learning strategy alongside the heuristic one above: instead of
# growing the tree greedily from an impurity search, it asks a SAT solver
# for a tree that is provably optimal (`SATConfig`), or for one that is
# grown greedily and only calls the solver on small terminal regions
# (`HybridConfig`). both reuse `DecisionGraph`, `Node` and `apply` as-is --
# see `decisiontrees/sat/decode.jl` for how the two strategies share a
# single graph representation.
export SATConfig, HybridConfig, SATOptimal, SATHybrid
include("decisiontrees/sat/types.jl")
include("decisiontrees/sat/tree_skeleton.jl")
include("decisiontrees/sat/encode.jl")
include("decisiontrees/sat/decode.jl")
include("decisiontrees/sat/fit.jl")
include("decisiontrees/sat/apply.jl")

end
