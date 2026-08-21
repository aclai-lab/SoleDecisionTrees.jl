# ---------------------------------------------------------------------------- #
#                                   utils                                      #
# ---------------------------------------------------------------------------- #
@inline function fork!(node::BufferNode{R,T}) where {R,T}
    ind = node.split_at
    region = node.region
    features = node.features

    node.l = BufferNode{R,T}(
        features, region[one(R):ind], node.depth + one(R))
    node.r = BufferNode{R,T}(
        features, region[(ind+one(R)):end], node.depth + one(R))
end

function init(
    data::TreeData{M,R,T}
) where {M<:Classifier,R,T}
    return (
        BufferState{M,R,T}(data.nobs, length(data.classnames)),
        make_tree_graph(R))
end

function init(
    data::TreeData{M,R,T}
) where {M<:Regressor,R,T}
    return (
        BufferState{M,R,T}(data.nobs),
        make_tree_graph(R))
end

make_tree_graph(::Type{R}) where R = MetaGraph(
    SimpleDiGraph{R}();
    label_type=R,
    vertex_data_type=AbstractNode,
    edge_data_type=Symbol,
    graph_data="decision tree",
)

# ---------------------------------------------------------------------------- #
#                      decision tree classification fit                        #
# ---------------------------------------------------------------------------- #
function fit(
    config::DecisionTree{M,R,T,L},
    data::TreeData{M,R,T}
) where {M<:AbstractMethod,R,T,L}
    buffer, nodes = init(data)
    buffer.idxs = Vector(one(R):data.nobs)

    root = BufferNode{R,T}(trues(data.nfeats), one(R):data.nobs, zero(R))
    stack = Tuple{BufferNode{R,T},R,Symbol}[(root, one(R), :root)]
    id = zero(R)

    @inbounds while length(stack) > 0
        node, parent, side = pop!(stack)
        node.node_id = id += one(R)

        is_node = split!(
            nodes,
            node,
            config,
            data,
            buffer
        )

        nodes[parent, id] = side

        if is_node
            fork!(node)
            push!(stack, (node.r, id, :right))
            push!(stack, (node.l, id, :left))
        end
    end

    return DecisionGraph{R,T}(nodes, GraphConfig(data.vnames, data.classnames))
end

fit(config::DecisionTree, X::AbstractMatrix, y::CategoricalArray; kwargs...) =
    fit(config, TreeData(config, X, y; kwargs...))

fit(
    config::DecisionTree{M},
    X::AbstractMatrix,
    y::AbstractVector{<:Union{AbstractString,Symbol,Char,Integer}};
    kwargs...
) where {M<:Classifier} =
    fit(config, X, categorical(y); kwargs...)

fit(
    config::DecisionTree{M},
    X::AbstractMatrix,
    y::AbstractVector{<:Real};
    kwargs...
) where {M<:Regressor} =
    fit(config, TreeData(config, X, y; kwargs...))

fit(
    config::DecisionTree,
    Xdf::AbstractDataFrame,
    y::AbstractVector;
    vnames=names(Xdf),
    kwargs...
) = fit(config, Matrix(Xdf), y; vnames=String.(vnames), kwargs...)
