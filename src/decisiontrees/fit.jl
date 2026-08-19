# ---------------------------------------------------------------------------- #
#                                   utils                                      #
# ---------------------------------------------------------------------------- #
function levels(y::CategoricalArray{T}, U::Type{<:Unsigned}) where T
    cnames = sort!(unique(y))
    dict = Dict{T,U}(v => i for (i, v) in enumerate(cnames))
    return map(t -> dict[t], y), cnames
end

# ---------------------------------------------------------------------------- #
#                      decision tree classification fit                        #
# ---------------------------------------------------------------------------- #
function fit(
    config::DecisionTree{M,R,T,L},
    data::TreeData{M,R,T}
) where {M,R,T,L}
    config.max_features == 0 && (config.max_features = nfeats)

    # init
    classnames, y_coded = assign(R, y)
    buf_config = BufferConfig{M,R}(nobs, nfeats, vnames, classnames)
    buf_state = BufferState{M,R,T}(nobs, length(classnames))
    # idxs = Vector(one(U):nobs)
    # nodes = make_tree_graph(U)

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

    buf_config, buf_state
end

# function fit(
#     config::DecisionTreeRegressor{R,L},
#     X::Matrix{T},
#     y::Vector{S};
#     vnames::Vector{String}=["V$i" for i in 1:size(X, 2)]
# ) where {R<:Float,L<:LossFunction,T<:Float,S<:RLabel}
#     nobs, nfeats = size(X)
#     config.max_features == 0 && (config.max_features = nfeats)

#     buf_config = BufferRegressorConfig(nobs, nfeats, vnames)

#     @assert length(y) == nobs "X and y dimension mismatch."
#     @assert length(vnames) == nfeats "X and vnames dimension mismatch."
#     check_missing(X, y)

#     buf_state = BufferRegressorState(X, y, nobs)

# end

# fit(config::DecisionTree, X, y; kwargs...) = fit(config, TreeData(config, X, y; kwargs...))
# fit(config::DecisionTree{M,R,T}, data::TreeData{M,R,T}) where {M,R,T} = # the one real fit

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
