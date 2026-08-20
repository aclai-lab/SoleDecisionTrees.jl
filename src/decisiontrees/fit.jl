# ---------------------------------------------------------------------------- #
#                                   utils                                      #
# ---------------------------------------------------------------------------- #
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

    root = BufferNode{R,T}(collect(one(R):data.nfeats), one(R):data.nobs, zero(R))
    stack = Tuple{BufferNode{R,T},R,Symbol}[(root, one(R), :root)]
    # id = zero(R)

#     @inbounds while length(stack) > 0
        node, parent, side = pop!(stack)
#         node.node_id = id += one(U)

        is_node = split!(
            nodes,
            node,
            config,
            X,
            y_coded,
            w,
            buffer,
            idxs,
            config.rng
        )

#         nodes[parent, id] = side

#         if is_node
#             fork!(node)
#             push!(stack, (node.r, id, :right))
#             push!(stack, (node.l, id, :left))
#         end
#     end

#     return DecisionGraph{S,T}(nodes, GraphInfo(vnames, classnames))

end

# function fit(
#     config::DecisionTree{M,R,T,L},
#     data::TreeData{M,R,T}
# ) where {M<:Regressor,R,T,L}
#     buf_state = BufferState{M,R,T}(data.nobs)
# end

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

fit(config::DecisionTree, X, y; kwargs...) = fit(config, TreeData(config, X, y; kwargs...))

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
