# ---------------------------------------------------------------------------- #
#                             apply graph walking                              #
# ---------------------------------------------------------------------------- #
function apply(
    tree::MetaGraph{R,G},
    v::R,
    instance::SubArray{T, 1}
) where {R<:Unsigned,G<:SimpleGraph,T<:AbstractFloat}
    while length(tree.graph.fadjlist[v]) > 1 
        dir = instance[tree[v].feature] < tree[v].threshold ?
            1 : 2
        v = tree.graph.fadjlist[v][dir+1]
    end

    return tree[v].outcome
end

function apply(
    ::Type{M},
    tree::MetaGraph{R,G},
    X::Matrix{T}
) where {M<:Classifier,R<:Unsigned,G<:SimpleGraph,T<:AbstractFloat}
    predictions = Vector{R}(undef, size(X,1))

    for i in axes(X, 1)
        predictions[i] = R(apply(tree, one(R), @view X[i, :]))
    end

    return predictions
end

function apply(
    ::Type{M},
    tree::MetaGraph{R,G},
    X::Matrix{T}
) where {M<:Regressor,R<:Unsigned,G<:SimpleGraph,T<:AbstractFloat}
    predictions = Vector{T}(undef, size(X,1))

    for i in axes(X, 1)
        predictions[i] = apply(tree,  one(R), @view X[i,:])
    end

    return predictions
end

apply(d::DecisionGraph{M,R,T}, args...) where{M,R,T} =
    apply(M, d.graph, args...)
