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
mutable struct DecisionGraph{M,R,T} # <: SM.AbstractModel{S}
    graph::MetaGraph
    config::GraphConfig

    function DecisionGraph{M,R,T}(
        config::GraphConfig=GraphConfig()
    ) where {M,R,T}
        graph = MetaGraph(
            SimpleDiGraph{R}();
            label_type=R,
            vertex_data_type=Union{Atom{T},ConstantModel{String}},
            edge_data_type=Symbol 
        )
        new{M,R,T}(graph, config)
    end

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
make_tree_graph(
    ::Type{M},
    ::Type{T}
) where {M<:AbstractMethod,T<:Unsigned} = MetaGraph(
    SimpleDiGraph{T}();
    label_type=T,
    vertex_data_type=Node,
    edge_data_type=Symbol,
    graph_data=Classifier
)

