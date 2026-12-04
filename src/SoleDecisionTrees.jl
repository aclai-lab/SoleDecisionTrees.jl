module SoleDecisionTrees

using Graphs
using MetaGraphsNext

using StatsBase: countmap, sample, sample!
using LinearAlgebra: Symmetric, eigen, BLAS

using CategoricalArrays
using DataFrames
using Random

# ---------------------------------------------------------------------------------------- #
#                                         types                                            #
# ---------------------------------------------------------------------------------------- #
const TestOperator = (<)

abstract type AbstractConfig end
abstract type AbstractFeatsMethod end
abstract type AbstractWeights end
abstract type AbstractBestGuess end
abstract type AbstractVoting end

abstract type AbstractMethod end
abstract type Classifier <: AbstractMethod end
abstract type Regressor <: AbstractMethod end

abstract type AbstractLoss end
abstract type ClassificationLoss <: AbstractLoss end
abstract type RegressionLoss <: AbstractLoss end

abstract type AbstractSoleStruct end
abstract type AbstractSoleModel end

# ---------------------------------------------------------------------------------------- #
#                                    data structures                                       #
# ---------------------------------------------------------------------------------------- #
# initialize the empty graph a tree will be grown into
@inline make_tree_graph(::Type{T}) where {T<:AbstractFloat} =
    MetaGraph(
        Graph{Int}();
        label_type=Int,
        vertex_data_type=Node{T},
        edge_data_type=Symbol,
        graph_data="decision tree",
    )

export Gini, Entropy, DKM, Twoing, Hellinger, Tsallis, Renyi,
    Anova, FriedmanMSE, Poisson, Gamma, Tweedie
include("loss/interface.jl")

include("utils/check_args.jl")
include("utils/sort.jl")

include("decisiontree/node.jl")
include("decisiontree/buffer.jl")

export All, Sqrt, Log2, Third, Frac, NFeats
include("utils/features.jl")
export None, Classes, SubSamples
include("utils/weights.jl")
export Hard, Soft
include("utils/voting.jl")

export DecisionTreeSetup, Classifier, Regressor
include("decisiontree/setup.jl")

@inline init(::Type{T}, root::BufferNode) where {T<:AbstractFloat} =
    make_tree_graph(T), Tuple{BufferNode,Int,Symbol}[(root, 1, :root)], 0

include("loss/classification.jl")
include("loss/regression.jl")

# ---------------------------------------------------------------------------------------- #
#                                        includes                                          #
# ---------------------------------------------------------------------------------------- #
export SoleDecisionTree, apply
include("decisiontree/split_classification.jl")
include("decisiontree/split_regression.jl")
include("decisiontree/soledecisiontree.jl")

export RandomForestSetup, SoleRandomForest
include("randomforest/setup.jl")
include("randomforest/solerandomforest.jl")

export apply
include("utils/apply.jl")

export OOBClassification, OOBRegression, oob_predict
include("randomforest//oob.jl")

end
