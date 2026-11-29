# ---------------------------------------------------------------------------------------- #
#                                  apply graph walking                                     #
# ---------------------------------------------------------------------------------------- #
function apply(
    tree::MetaGraph{<:Integer,<:SimpleGraph},
    v::Int,
    instance::SubArray{T, 1}
) where {T<:AbstractFloat}
    while length(tree.graph.fadjlist[v]) > 1 
        dir = instance[tree[v].feature] < tree[v].threshold ? 1 : 2
        v = tree.graph.fadjlist[v][dir+1]
    end

    return tree[v].outcome
end

function apply(
    ::Type{L},
    tree::MetaGraph{<:Integer,<:SimpleGraph},
    X::Matrix{T}
) where {L<:ClassificationLoss,T<:AbstractFloat}
    predictions = Vector{Int}(undef, size(X,1))

    @inbounds for i in axes(X, 1)
        predictions[i] = apply(tree, 1, @view X[i, :])
    end

    return predictions
end

function apply(
    ::Type{L},
    tree::MetaGraph{<:Integer,<:SimpleGraph},
    X::Matrix{T}
) where {L<:RegressionLoss,T<:AbstractFloat}
    predictions = Vector{T}(undef, size(X,1))

    @inbounds for i in axes(X, 1)
        predictions[i] = apply(tree,  1, @view X[i,:])
    end

    return predictions
end

@inline apply(d::SoleDecisionTree{L,T}, args...) where{L,T} =
    apply(L, d.graph.graph, args...)
