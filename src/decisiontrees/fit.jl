# ---------------------------------------------------------------------------- #
#                                   utils                                      #
# ---------------------------------------------------------------------------- #
"""
    assign(y::AbstractVector{T}) -> (classnames, y_coded)

Encode a label vector `y` into UInt8 indices.

Returns a tuple:
- `classnames`: unique class labels in sorted order
- `y_coded`: `UInt8` vector where each element is the index of the
  corresponding label in `classnames`
"""
function assign(::Type{R}, y::CategoricalArray{S}) where {R<:Unsigned,S<:CLabel}
    classnames = sort!(unique(y))
    dict = Dict{S,R}(v => i for (i, v) in enumerate(classnames))
    return classnames, map(t -> dict[t], y)
end

"""
    default_weights(y::AbstractVector{L}) where {L<:CLabel}::AbstractVector{<:Number}

Return a class-rebalancing weight vector, given a label vector `y`
(classification case).
"""
function balance_weights(
    ::Matrix{T},
    y::AbstractVector{S}
) where {T<:Float,S<:CLabel}
    counts = countmap(y)
    allequal(values(counts)) && return ones(T, length(y))

    n = length(y)
    n_classes = length(counts)
    target = S(n / n_classes)
    weights_map = Dict{T,S}(c => target / k for (c, k) in counts)
    w = getindex.(Ref(weights_map), y)

    return w ./ sum(w)
end

function check_missing(
    X::Matrix{T},
    y::AbstractVector{S}
) where {T<:Float,S<:Label}
    isinvalid(v) =
        ismissing(v) || isnothing(v) || (v isa AbstractFloat && isnan(v))

    any(isinvalid, X) &&
        throw(ArgumentError("X contains missing, nothing or NaN values."))
    any(isinvalid, y) &&
        throw(ArgumentError("y contains missing, nothing or NaN values."))
    return nothing
end

function levels(y::CategoricalArray{T}, U::Type{<:Unsigned}) where T
    cnames = sort!(unique(y))
    dict = Dict{T,U}(v => i for (i, v) in enumerate(cnames))
    return map(t -> dict[t], y), cnames
end

# ---------------------------------------------------------------------------- #
#                      decision tree classification fit                        #
# ---------------------------------------------------------------------------- #
function fit(
    config::DecisionTreeClassifier{R,L},
    X::Matrix{T},
    y::CategoricalArray{S};
    w::Vector{T}=balance_weights(X, y),
    vnames::Vector{String}=["V$i" for i in 1:size(X, 2)]
) where {R<:Unsigned,L<:LossFunction,T<:Float,S<:CLabel}
    nobs, nfeats = size(X)
    config.max_features == 0 && (config.max_features = nfeats)
    classnames, y_coded = assign(R, y)

    buf_config = BufferConfig(nobs, nfeats, classnames, vnames)

    @assert length(y) == nobs "X and y dimension mismatch."
    @assert length(vnames) == nfeats "X and vnames dimension mismatch."
    check_missing(X, y)

    # y_coded, cnames = levels(y, R)
    # config.nclass = length(cnames)
    # wt, config.prior = weights(y_coded, config.nclass)

    # config = DecisionTreeClassifier()
    # config.nclass = length(cnames)
    # wt, config.prior = weights(y_coded, config.nclass)

    # return _fit(config, X, y_coded, wt, vnames)

    buf_config
end

# ---------------------------------------------------------------------------- #
#                        decision tree regression fit                          #
# ---------------------------------------------------------------------------- #
# function fit(
#     config::DecisionTree{Regressor,U},
#     X::Matrix{T},
#     y::Union{Vector{S},SubArray{S,1}};
#     kwargs...
# ) where {T<:Float,S<:RLabel}
#     config.nobs, config.nfeats = size(X)

#     @assert length(y) == config.nobs "X and y dimension mismatch."
#     check_missing(X, y)

#     return _fit(config, X, y, ones(T, config.nobs)
# )
# end

# ---------------------------------------------------------------------------- #
#                                 fit helper                                   #
# ---------------------------------------------------------------------------- #
function fit(
    config::AbstractConfig,
    X::AbstractDataFrame,
    y::CategoricalArray;
    kwargs...
)
    haskey(kwargs, :vnames) ?
        fit(config, Matrix(X), y; kwargs...) :
        fit(config, Matrix(X), y; vnames=names(X), kwargs...)
end

function fit(
    config::DecisionTreeClassifier,
    X::AbstractDataFrame,
    y::AbstractVector;
    kwargs...
)
    haskey(kwargs, :vnames) ?
        fit(config, Matrix(X), CategoricalArray(y); kwargs...) :
        fit(config, Matrix(X), CategoricalArray(y); vnames=names(X), kwargs...)
end

function fit(
    config::DecisionTreeClassifier,
    X::Matrix{T},
    y::AbstractVector;
    kwargs...
) where {T<:Float}
    fit(config, X, CategoricalArray(y); kwargs...)
end

# function fit(
#     config::DecisionTreeClassifier{U,L},
#     X::Matrix{S},
#     y::Vector{T};
#     w::Vector{S}=balance_weights(X, y),
#     vnames::Vector{String}=["V$i" for i in 1:size(X, 2)]
# ) where {U<:Unsigned,L<:LossFunction,S<:Float,T<:SM.CLabel}
#     nobs, nfeats = U.(size(X))
#     config.max_features == 0 && (config.max_features = nfeats)
#     classnames, y_coded = assign(U, y)

#     buffer = BufferState(X, y_coded, w, classnames, vnames, nobs)
#     idxs = Vector(one(U):nobs)

#     nodes = make_tree_graph(U)

#     root = BufferNode{U,S}(collect(one(U):nfeats), one(U):nobs, zero(U))
#     stack = Tuple{BufferNode{U,S},U,Symbol}[(root, one(U), :root)]
#     id = zero(U)

#     @inbounds while length(stack) > 0
#         node, parent, side = pop!(stack)
#         node.node_id = id += one(U)

#         is_node = split!(
#             nodes,
#             node,
#             config,
#             X,
#             y_coded,
#             w,
#             buffer,
#             idxs,
#             config.rng
#         )

#         nodes[parent, id] = side

#         if is_node
#             fork!(node)
#             push!(stack, (node.r, id, :right))
#             push!(stack, (node.l, id, :left))
#         end
#     end

#     return DecisionGraph{S,T}(nodes, GraphInfo(vnames, classnames))
# end