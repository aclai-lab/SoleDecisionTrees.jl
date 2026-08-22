# ---------------------------------------------------------------------------- #
#                                   utils                                      #
# ---------------------------------------------------------------------------- #
function assign(
    ::Type{R},
    y::AbstractVector{S}
) where {R,S}
    classnames = sort!(unique(y))
    dict = Dict{S,R}(v => i for (i, v) in enumerate(classnames))
    return string.(Vector(classnames)), map(t -> dict[t], y)
end

function balance_weights(
    ::Matrix{T},
    y::Vector{R}
) where {T<:Float,R<:Unsigned}
    counts = countmap(y)
    allequal(values(counts)) && return ones(T, length(y))

    n = length(y)
    n_classes = length(counts)
    target = T(n / n_classes)
    weights_map = Dict{R,T}(c => target / k for (c, k) in counts)
    
    return T[weights_map[c] for c in y]
end

function check_data(
    X::Matrix{T},
    y::Vector{R},
    vnames::Vector{String}
) where {R<:Unsigned,T<:Float}
    nobs, nfeats = R.(size(X))
    @assert length(y) == nobs "X and y dimension mismatch."
    @assert length(vnames) == nfeats "X and vnames dimension mismatch."
    check_missing(X, y)

    return nobs, nfeats
end

function check_data(
    ::Type{R},
    X::Matrix{T},
    y::Vector{T},
    vnames::Vector{String}
) where {R<:Unsigned,T<:Float}
    nobs, nfeats = R.(size(X))
    @assert length(y) == nobs "X and y dimension mismatch."
    @assert length(vnames) == nfeats "X and vnames dimension mismatch."
    check_missing(X, y)

    return nobs, nfeats
end

function check_missing(
    X::Matrix{T},
    y::Vector{<:Union{R,T}}
) where {R<:Unsigned,T<:Float}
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

make_tree_graph(::Type{T}) where T = MetaGraph(
    SimpleDiGraph{T}();
    label_type=T,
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
    y::Vector{R};
    w::Vector{T}=balance_weights(X, y),
    vnames::Vector{String}=["V$i" for i in axes(X,2)],
    classnames::Vector{String}
) where {M<:Classifier,R<:Unsigned,T<:Float,L<:LossFunction}
    nobs, nfeats = check_data(X, y, vnames)
    buffer = BufferClass{M,R,T}(nobs, R(length(classnames)))
    nodes = make_tree_graph(R)

    root = BufferNode{R,T}(trues(nfeats), one(R):nobs, zero(R))
    stack = Tuple{BufferNode{R,T},R,Symbol}[(root, one(R), :root)]
    id = zero(R)

    @inbounds while length(stack) > 0
        node, parent, side = pop!(stack)
        node.node_id = id += one(R)

        is_node = split!(
            nodes,
            node,
            config,
            buffer,
            X,
            y,
            w,
            vnames,
            classnames
        )

        nodes[parent, id] = side

        if is_node
            fork!(node)
            push!(stack, (node.r, id, :right))
            push!(stack, (node.l, id, :left))
        end
    end

    return DecisionGraph{R,T}(nodes, GraphConfig(vnames, classnames))
end

function fit(
    config::DecisionTree{M,R,T,L},
    X::Matrix{T},
    y::Vector{T};
    vnames::Vector{String}=["V$i" for i in axes(X,2)]
) where {M<:Regressor,R<:Unsigned,T<:Float,L<:LossFunction}
    nobs, nfeats = check_data(R, X, y, vnames)
    buffer = BufferReg{M,R,T}(nobs)
    nodes = make_tree_graph(R)

    root = BufferNode{R,T}(trues(nfeats), one(R):nobs, zero(R))
    stack = Tuple{BufferNode{R,T},R,Symbol}[(root, one(R), :root)]
    id = zero(R)

    @inbounds while length(stack) > 0
        node, parent, side = pop!(stack)
        node.node_id = id += one(R)

        is_node = split!(
            nodes,
            node,
            config,
            buffer,
            X,
            y,
            vnames
        )

        nodes[parent, id] = side

        if is_node
            fork!(node)
            push!(stack, (node.r, id, :right))
            push!(stack, (node.l, id, :left))
        end
    end

    return DecisionGraph{R,T}(nodes, GraphConfig(vnames))
end

@inline fit(
    config::DecisionTree{M,R,T},
    X::AbstractMatrix,
    y::AbstractVector{<:CLabel};
    kwargs...
) where {M<:Classifier,R<:Unsigned,T<:Float} = begin
    classnames, y_coded = assign(R, y)
    fit(
        config,
        X isa Matrix{T} ? X : Matrix{T}(X),
        y_coded;
        classnames,
        kwargs...
    )
end

@inline fit(
    config::DecisionTree{M,R,T},
    Xdf::AbstractDataFrame,
    y::AbstractVector;
    vnames=names(Xdf),
    kwargs...
) where {M<:Classifier,R<:Unsigned,T<:Float} = begin
    classnames, y_coded = assign(R, y)
    fit(config, Matrix{T}(Xdf), y_coded; vnames, classnames, kwargs...)
end

@inline fit(
    config::DecisionTree{M,R,T},
    X::AbstractMatrix,
    y::AbstractVector;
    kwargs...
) where {M<:Regressor,R,T<:Float} =
    fit(config, X isa Matrix{T} ? X : Matrix{T}(X), Vector{T}(y); kwargs...)

@inline fit(
    config::DecisionTree{M,R,T},
    Xdf::AbstractDataFrame,
    y::AbstractVector;
    vnames=names(Xdf),
    kwargs...
) where {M<:Regressor,R,T<:Float} =
    fit(config, Matrix{T}(Xdf), Vector{T}(y); vnames, kwargs...)
