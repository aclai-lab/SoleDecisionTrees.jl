# ---------------------------------------------------------------------------- #
#                              input preparation                               #
# ---------------------------------------------------------------------------- #
# map categorical labels onto unsigned integer of type `R`
# sort classlabels
function assign(::Type{R}, y::AbstractVector{S}) where {R,S}
    classlabels = sort!(unique(y))
    dict = Dict{S,R}(v => i for (i, v) in enumerate(classlabels))
    return string.(classlabels), [dict[t] for t in y]
end

# compute class-balancing weights for the encoded labels `y`.
function balance_weights(
    ::Type{T},
    y::Vector{R}
) where {R,T<:AbstractFloat}
    counts = countmap(y)
    nclasses = length(counts)
    n = length(y)
    target = T(n / nclasses)

    return [target / k for (_, k) in counts]
end

function check_data(
    X::Matrix{T},
    y::Vector{R},
    vnames::Vector{String}
) where {R,T<:AbstractFloat}
    nobs, nfeats = R.(size(X))
    @assert length(y) == nobs "X and y dimension mismatch."
    @assert length(vnames) == nfeats "X and vnames dimension mismatch."
    check_missing(X, y)

    return nobs, nfeats
end

function check_data(
    ::Type{R},
    ::Type{L},
    X::Matrix{T},
    y::Vector{T},
    vnames::Vector{String}
) where {R,T<:AbstractFloat,L<:RegressionLoss}
    nobs, nfeats = R.(size(X))
    @assert length(y) == nobs "X and y dimension mismatch."
    @assert length(vnames) == nfeats "X and vnames dimension mismatch."

    L === Gamma && @assert y > 0 "Gamma requires strictly positive targets."
    L === Poisson && @assert y ≥ 0 "Poisson requires non-negative targets."
    L <: Tweedie && begin
        @assert y ≥ 0 "Tweedie requires non-negative targets."
    end

    check_missing(X, y)

    return nobs, nfeats
end

function check_missing(
    X::Matrix{T},
    y::Vector{<:Union{R,T}}
) where {R,T<:AbstractFloat}
    isinvalid(v) =
        ismissing(v) || isnothing(v) || (v isa AbstractFloat && isnan(v))

    any(isinvalid, X) &&
        throw(ArgumentError("X contains missing, nothing or NaN values."))
    any(isinvalid, y) &&
        throw(ArgumentError("y contains missing, nothing or NaN values."))
    return nothing
end

@inline defaultnames(n::Int) = ["V$i" for i in 1:n]

function init(
    root::BufferNode{R,T}
) where {R,T}
    return make_tree_graph(R,T),
        Tuple{BufferNode{R,T},R,Symbol}[(root, one(R), :root)],
        zero(R)
end

# ---------------------------------------------------------------------------- #
#                      decision tree classification fit                        #
# ---------------------------------------------------------------------------- #
function fit(
    config::DecisionTreeConfig{L,R,T},
    X::Matrix{T},
    y::Vector{R};
    w::Vector{T}=balance_weights(T, y),
    vnames::Vector{String}=defaultnames(size(X, 2)),
    classlabels::Vector{String}
) where {L<:ClassificationLoss,R<:UInt32,T<:AbstractFloat}
    nobs, nfeats = check_data(X, y, vnames)
    buffer = ClassificationBuffer{L,R,T}(nobs, R(length(classlabels)), nfeats)
    # nodes = make_tree_graph(R,T)
    # stack = Tuple{BufferNode{R,T},R,Symbol}[(buffer.node, one(R), :root)]
    # id = zero(R)
    nodes, stack, id = init(buffer.node)

    @inbounds while length(stack) > 0
        buffer.node, parent, side = pop!(stack)
        buffer.node.node_id = id += one(R)

        is_node = split!(nodes, config, buffer, X, y, w, classlabels)

        nodes[parent, id] = side

        if is_node
            fork!(buffer.node)
            push!(stack, (buffer.node.r, id, :right))
            push!(stack, (buffer.node.l, id, :left))
        end
    end

    return DecisionGraph{L,R,T}(nodes, GraphConfig(vnames, classlabels))
end

function fit(
    config::DecisionTreeConfig{L,R,T},
    X::Matrix{T},
    y::Vector{T};
    vnames::Vector{String}=defaultnames(size(X, 2))
) where {L<:RegressionLoss,R<:UInt32,T<:AbstractFloat}
    nobs, nfeats = check_data(R, L, X, y, vnames)
    buffer = RegressionBuffer{L,R,T}(nobs, nfeats)
    # nodes = make_tree_graph(R,T)
    # stack = Tuple{BufferNode{R,T},R,Symbol}[(buffer.node, one(R), :root)]
    # id = zero(R)
    nodes, stack, id = init(buffer.node)

    @inbounds while length(stack) > 0
        buffer.node, parent, side = pop!(stack)
        buffer.node.node_id = id += one(R)

        is_node = split!(nodes, config, buffer, X, y)

        nodes[parent, id] = side

        if is_node
            fork!(buffer.node)
            push!(stack, (buffer.node.r, id, :right))
            push!(stack, (buffer.node.l, id, :left))
        end
    end

    return DecisionGraph{L,R,T}(nodes, GraphConfig(vnames))
end

@inline fit(
    config::DecisionTreeConfig{L,R,T},
    X::AbstractMatrix,
    y::AbstractVector{<:CLabel};
    kwargs...
) where {L<:ClassificationLoss,R<:UInt32,T<:AbstractFloat} = begin
    classlabels, y_coded = assign(R, y)
    fit(
        config,
        X isa Matrix{T} ? X : Matrix{T}(X),
        y_coded;
        classlabels,
        kwargs...
    )
end

@inline fit(
    config::DecisionTreeConfig{L,R,T},
    Xdf::AbstractDataFrame,
    y::AbstractVector;
    vnames=names(Xdf),
    kwargs...
) where {L<:ClassificationLoss,R<:UInt32,T<:AbstractFloat} = begin
    classlabels, y_coded = assign(R, y)
    fit(config, Matrix{T}(Xdf), y_coded; vnames, classlabels, kwargs...)
end

@inline fit(
    config::DecisionTreeConfig{L,R,T},
    X::AbstractMatrix,
    y::AbstractVector;
    kwargs...
) where {L<:RegressionLoss,R,T<:AbstractFloat} =
    fit(config, X isa Matrix{T} ? X : Matrix{T}(X), Vector{T}(y); kwargs...)

@inline fit(
    config::DecisionTreeConfig{L,R,T},
    Xdf::AbstractDataFrame,
    y::AbstractVector;
    vnames=names(Xdf),
    kwargs...
) where {L<:RegressionLoss,R,T<:AbstractFloat} =
    fit(config, Matrix{T}(Xdf), Vector{T}(y); vnames, kwargs...)
