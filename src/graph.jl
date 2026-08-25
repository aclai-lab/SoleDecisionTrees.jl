# ---------------------------------------------------------------------------- #
#                                    utils                                     #
# ---------------------------------------------------------------------------- #
struct GraphConfig <: AbstractConfig
    featurenames::Vector{String}
    classnames::Vector{String}

    GraphConfig(
        featurenames::Vector{String},
        classnames::Vector{String}
    ) = new(featurenames, classnames)

    GraphConfig(
        featurenames::Vector{String}
    ) = new(featurenames, String[])

    GraphConfig() = new(String[], String[])
end

# ---------------------------------------------------------------------------- #
#                        decision tree, graph version                          #
# ---------------------------------------------------------------------------- #
mutable struct DecisionGraph{M,R,T} # <: SM.AbstractModel{S}
    graph::MetaGraph{R, SimpleDiGraph{R}}
    config::GraphConfig

    function DecisionGraph{M,R,T}(
        graph::MetaGraph,
        config::GraphConfig=GraphConfig()
    ) where {M,R,T}
        new{M,R,T}(graph, config)
    end
end

# ---------------------------------------------------------------------------- #
#                              graph initializer                               #
# ---------------------------------------------------------------------------- #
make_tree_graph(::Type{R},::Type{T}) where {R<:Unsigned,T<:Float} = MetaGraph(
    Graph{R}();
    label_type=R,
    vertex_data_type=Node{R,T},
    edge_data_type=Symbol,
    graph_data="decision tree",
)
