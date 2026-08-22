# ---------------------------------------------------------------------------- #
#                                   utils                                      #
# ---------------------------------------------------------------------------- #
function assign(
    ::Type{R},
    y::CategoricalArray{S}
) where {R,S}
    classnames = sort!(unique(y))
    dict = Dict{S,R}(v => i for (i, v) in enumerate(classnames))
    return classnames, map(t -> dict[t], y)
end

function balance_weights(
    ::Matrix{T},
    y::CategoricalArray
) where T<:Float
    counts = countmap(y)
    allequal(values(counts)) && return ones(T, length(y))

    n = length(y)
    n_classes = length(counts)
    target = T(n / n_classes)
    weights_map = Dict{S,T}(c => target / k for (c, k) in counts)
    
    return T[weights_map[c] for c in y]
end

function check_data(
    X::Matrix{T},
    y::CategoricalArray,
    vnames::Vector{String}
) where T<:Float
    nobs, nfeats = size(X)
    @assert length(y) == nobs "X and y dimension mismatch."
    @assert length(vnames) == nfeats "X and vnames dimension mismatch."
    check_missing(X, y)

    return nobs, nfeats
end

function check_missing(
    X::Matrix{T},
    y::CategoricalArray,
) where T<:Float
    isinvalid(v) =
        ismissing(v) || isnothing(v) || (v isa AbstractFloat && isnan(v))

    any(isinvalid, X) &&
        throw(ArgumentError("X contains missing, nothing or NaN values."))
    any(isinvalid, y) &&
        throw(ArgumentError("y contains missing, nothing or NaN values."))
    return nothing
end

@inline function fork!(node::BufferNode{R,T}) where {R,T}
    ind = node.split_at
    region = node.region
    features = node.features

    node.l = BufferNode{R,T}(
        features, region[one(R):ind], node.depth + one(R))
    node.r = BufferNode{R,T}(
        features, region[(ind+one(R)):end], node.depth + one(R))
end

# function init(
#     data::TreeData{M,R,T}
# ) where {M<:Classifier,R,T}
#     return (
#         BufferState{M,R,T}(data.nobs, length(data.classnames)),
#         make_tree_graph(R))
# end

# function init(
#     data::TreeData{M,R,T}
# ) where {M<:Regressor,R,T}
#     return (
#         BufferState{M,R,T}(data.nobs),
#         make_tree_graph(R))
# end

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
    X::Matrix{T},
    y::CategoricalArray;
    w::Vector{T}=balance_weights(X, y),
    vnames::Vector{String}=["V$i" for i in axes(X,2)]
) where {M<:AbstractMethod,R,T<:Float,L}
    X, nobs, nfeats = check_data(X, y, vnames)
    classnames, y_coded = assign(R, y)

    buffer = BufferState{M,R,T}(nobs, length(classnames))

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
            # data,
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

# fit(config::DecisionTree, X::AbstractMatrix, y::CategoricalArray; kwargs...) =
#     fit(config, TreeData(config, X, y; kwargs...))

fit(
    config::DecisionTree{M,R,T},
    X::AbstractMatrix,
    y::AbstractVector{<:Union{AbstractString,Symbol,Char,Integer}};
    kwargs...
) where {M<:Classifier,R,T} =
    fit(config, Matrix{T}X, categorical(y); kwargs...)

# fit(
#     config::DecisionTree{M},
#     X::AbstractMatrix,
#     y::AbstractVector{<:Real};
#     kwargs...
# ) where {M<:Regressor} =
#     fit(config, TreeData(config, X, y; kwargs...))

@inline fit(
    config::DecisionTree{M,R,T},
    Xdf::AbstractDataFrame,
    y::AbstractVector;
    vnames=names(Xdf),
    kwargs...
) where {M<:Classifier,R,T} = fit(
    config,
    Matrix{T}(Xdf),
    CategoricalArray(y);
    vnames=String.(vnames),
    kwargs...
)
