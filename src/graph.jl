# ---------------------------------------------------------------------------- #
#                                    utils                                     #
# ---------------------------------------------------------------------------- #
mutable struct GraphConfig <: AbstractConfig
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
mutable struct DecisionGraph{R,T} # <: SM.AbstractModel{S}
    graph::MetaGraph
    config::GraphConfig

    function DecisionGraph{R,T}(
        config::GraphConfig=GraphConfig()
    ) where {R,T}
        graph = MetaGraph(
            SimpleDiGraph{R}();
            label_type=R,
            vertex_data_type=Union{Atom,ConstantModel},
            edge_data_type=Symbol 
        )
        new{R,T}(graph, config)
    end

    function DecisionGraph{R,T}(
        graph::MetaGraph,
        config::GraphConfig=GraphConfig()
    ) where {R,T}
        new{R,T}(graph, config)
    end
end

# ---------------------------------------------------------------------------- #
#                              graph initializer                               #
# ---------------------------------------------------------------------------- #
make_tree_graph(::Type{T}) where T<:Unsigned = MetaGraph(
    SimpleDiGraph{T}();
    label_type=T,
    vertex_data_type=Union{Node,Leaf},
    edge_data_type=Symbol,
    graph_data="decision tree",
)

