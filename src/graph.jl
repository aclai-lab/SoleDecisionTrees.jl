# ---------------------------------------------------------------------------- #
#                                    utils                                     #
# ---------------------------------------------------------------------------- #
struct GraphConfig <: AbstractConfig
    featurenames::Vector{String}
    classlabels::Vector{String}

    GraphConfig(
        featurenames::Vector{String},
        classlabels::Vector{String}
    ) = new(featurenames, classlabels)

    GraphConfig(
        featurenames::Vector{String}
    ) = new(featurenames, String[])

    GraphConfig() = new(String[], String[])
end

# ---------------------------------------------------------------------------- #
#                        decision tree, graph version                          #
# ---------------------------------------------------------------------------- #
mutable struct DecisionGraph{L,R,T} # <: SM.AbstractModel{S}
    graph::MetaGraph
    config::GraphConfig

    function DecisionGraph{L,R,T}(
        graph::MetaGraph,
        config::GraphConfig=GraphConfig()
    ) where {L,R,T}
        new{L,R,T}(graph, config)
    end
end

# ---------------------------------------------------------------------------- #
#                              graph initializer                               #
# ---------------------------------------------------------------------------- #
# initialize the empty graph a tree will be grown into
@inline make_tree_graph(
    ::Type{R},
    ::Type{T}
) where {R<:Unsigned,T<:AbstractFloat} = MetaGraph(
    Graph{R}();
    label_type=R,
    vertex_data_type=Node{R,T},
    edge_data_type=Symbol,
    graph_data="decision tree",
)
