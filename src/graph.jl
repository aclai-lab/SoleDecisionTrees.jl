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
    graph::MetaGraph{R, SimpleDiGraph{R}}
    config::GraphConfig

    # function DecisionGraph{M,R,T}(
    #     config::GraphConfig=GraphConfig()
    # ) where {M,R,T}
    #     graph = MetaGraph(
    #         SimpleDiGraph{R}();
    #         label_type=R,
    #         vertex_data_type=Atom{T},
    #         edge_data_type=Symbol 
    #     )
    #     new{M,R,T}(graph, config)
    # end

    function DecisionGraph{M,R,T}(
        graph::MetaGraph{R, SimpleDiGraph{R}},
        config::GraphConfig=GraphConfig()
    ) where {M,R,T}
        new{M,R,T}(graph, config)
    end
end

# ---------------------------------------------------------------------------- #
#                              graph initializer                               #
# ---------------------------------------------------------------------------- #
# make_tree_graph(
#     ::Type{M},
#     ::Type{R},
#     ::Type{T},
#     ::Type{S}
# ) where {M<:AbstractMethod,R<:Unsigned,T<:Float,S} = MetaGraph(
#     SimpleDiGraph{R}();
#     label_type=R,
#     vertex_data_type=Node{R,T,S},
#     edge_data_type=Symbol,
#     graph_data=Classifier
# )

outcometype(::Type{<:Classifier}, ::Type{R}, ::Type{T}) where {R,T} = R
outcometype(::Type{<:Regressor},  ::Type{R}, ::Type{T}) where {R,T} = T

function make_tree_graph(::Type{M}, ::Type{R}, ::Type{T}) where {M<:AbstractMethod,R<:Unsigned,T<:Float}
    MetaGraph(
        SimpleDiGraph{R}();
        label_type=R,
        vertex_data_type=Node{R,T,outcometype(M,R,T)},
        edge_data_type=Symbol
    )
end

