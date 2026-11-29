# ---------------------------------------------------------------------------------------- #
#                              decision tree, graph version                                #
# ---------------------------------------------------------------------------------------- #
#     DecisionGraph{L<:AbstractLoss,T<:AbstractFloat}

# A fitted decision tree, stored as a graph. `L` is the loss it was fitted with
# and `T` the floating-point type of its thresholds and impurities.

# The model is kept in a general `MetaGraph` rather than a dedicated tree type on
# purpose: this is the groundwork for more expressive models (e.g. modal trees)
# whose structure won't fit a fixed binary left/right layout. Today the graph
# always holds a binary tree.

# Fields
# - `graph::MetaGraph`: built by `make_tree_graph`. Vertices are labelled with
#   `Int` ids assigned in pre-order and store a `Node{T}`; edges store `:left`,
#   `:right`, or `:root` (a self-loop on vertex 1).
# - `featurenames::Vector{String}`: names of the columns of `X`, indexed by
#   `Node.feature`.
# - `classlabels::Vector{String}`: class names, indexed by a classification
#   leaf's `outcome`. Empty for regression.

# `apply` walks the graph by the order of its adjacency lists, which is
# `[parent, left, right]` because of how ids are assigned. Changing the way the
# graph is built may require changing `apply`. See docs/src/graph.md for the
# full description.
struct DecisionGraph{L,T} <: AbstractSoleStruct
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
