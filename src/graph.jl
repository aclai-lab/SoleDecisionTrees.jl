# ---------------------------------------------------------------------------------------- #
#                              decision tree, graph version                                #
# ---------------------------------------------------------------------------------------- #
mutable struct DecisionGraph{L,T} <: AbstractSoleStruct
    graph::MetaGraph
    featurenames::Vector{String}
    classlabels::Vector{String}

    @inline DecisionGraph{L,T}(
        graph::MetaGraph,
        featurenames::Vector{String},
        classlabels::Vector{String}
    ) where {L<:AbstractLoss,T<:AbstractFloat} = new{L,T}(graph, featurenames, classlabels)

    @inline DecisionGraph{L,T}(
        graph::MetaGraph,
        featurenames::Vector{String}
    ) where {L<:AbstractLoss,T<:AbstractFloat} = new{L,T}(graph, featurenames, String[])

    @inline DecisionGraph{L,T}(
        graph::MetaGraph
    ) where {L<:AbstractLoss,T<:AbstractFloat} = new{L,T}(graph, String[], String[])
end

# ---------------------------------------------------------------------------------------- #
#                                    graph initializer                                     #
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
