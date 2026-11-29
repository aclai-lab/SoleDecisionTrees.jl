# ---------------------------------------------------------------------------------------- #
#                                 SoleDecisionTree struct                                  #
# ---------------------------------------------------------------------------------------- #
struct SoleDecisionTree{L<:AbstractLoss,T<:AbstractFloat} <: AbstractSoleModel
    setup::DecisionTreeSetup{L,T}
    graph::DecisionGraph{L,T}

    @inline SoleDecisionTree(
        setup::DecisionTreeSetup{L,T},
        graph::DecisionGraph{L,T}  
    ) where {L<:AbstractLoss,T<:AbstractFloat} = new{L,T}(setup, graph)
end

function _SoleDecisionTree(
    setup::DecisionTreeSetup{L,T},
    X::Matrix{T},
    y::Vector{Int},
    w::Vector{T},
    vnames::Vector{String},
    classlabels::Vector{String}
) where {L<:ClassificationLoss,T<:AbstractFloat}
    nobs, nfeats = check_data(L, X, y, vnames, classlabels)
    buffer = ClassificationBuffer{L,T}(nobs, length(classlabels))
    node = BufferNode(0, 1:nobs, trues(nfeats))
    nodes, stack, id = init(T, node)

    @inbounds while !isempty(stack)
        node, parent, side = pop!(stack)
        id += 1

        split_at = split!(nodes, setup, buffer, node, id, X, y, w, classlabels)

        nodes[parent, id] = side

        if split_at > 0
            l, r = fork(node, split_at)
            push!(stack, (r, id, :right))
            push!(stack, (l, id, :left))
        end
    end

    return DecisionGraph{L,T}(nodes, vnames, classlabels)
end

function _SoleDecisionTree(
    setup::DecisionTreeSetup{L,T},
    X::Matrix{T},
    y::Vector{T},
    vnames::Vector{String}
) where {L<:RegressionLoss,T<:AbstractFloat}
    nobs, nfeats = check_data(L, X, y, vnames)
    buffer = RegressionBuffer{L,T}(nobs)
    node = BufferNode(0, 1:nobs, trues(nfeats))
    nodes, stack, id = init(T, node)

    @inbounds while !isempty(stack)
        node, parent, side = pop!(stack)
        id += 1
        split_at = split!(nodes, setup, buffer, node, id, X, y)
        nodes[parent, id] = side

        if split_at > 0
            l, r = fork(node, split_at)
            push!(stack, (r, id, :right))
            push!(stack, (l, id, :left))
        end
    end

    return DecisionGraph{L,T}(nodes, vnames)
end

function SoleDecisionTree(
    setup::DecisionTreeSetup{L,T},
    X::Matrix{T},
    y::Vector{Int},
    w::Vector{T},
    vnames::Vector{String},
    classlabels::Vector{String}
) where {L<:ClassificationLoss,T<:AbstractFloat}
    return SoleDecisionTree(
        setup,
        _SoleDecisionTree(setup, X, y, w, vnames, classlabels)
    )
end

function SoleDecisionTree(
    setup::DecisionTreeSetup{L,T},
    X::Matrix{T},
    y::Vector{T},
    vnames::Vector{String}
) where {L<:RegressionLoss,T<:AbstractFloat}
    return SoleDecisionTree(
        setup,
        _SoleDecisionTree(setup, X, y, vnames)
    )
end

# ---------------------------------------------------------------------------------------- #
#                                         methods                                          #
# ---------------------------------------------------------------------------------------- #
@inline SoleDecisionTree(
    setup::DecisionTreeSetup{L,T},
    X::Matrix{T},
    y::Vector{Int};
    w::Vector{T}=balance_weights(T, y),
    vnames::Vector{String}=defaultnames(size(X, 2)),
    classlabels::Vector{String}=string.(sort!(unique(y)))
) where {L<:ClassificationLoss,T<:AbstractFloat} =
    SoleDecisionTree(setup, X, y, w, vnames, classlabels)

@inline SoleDecisionTree(
    setup::DecisionTreeSetup{L,T},
    X::Matrix{T},
    y::Vector{T};
    vnames::Vector{String}=defaultnames(size(X, 2))
) where {L<:RegressionLoss,T<:AbstractFloat} =
    SoleDecisionTree(setup, X, y, vnames)

@inline SoleDecisionTree(
    setup::DecisionTreeSetup{L,T},
    X::Matrix{<:AbstractFloat},
    y::Vector{Int};
    kwargs...
) where {L<:ClassificationLoss,T<:AbstractFloat} =
    SoleDecisionTree(setup, T.(X), y; kwargs...)

@inline SoleDecisionTree(
    setup::DecisionTreeSetup{L,T},
    X::Matrix{<:AbstractFloat},
    y::Vector{<:AbstractFloat};
    kwargs...
) where {L<:RegressionLoss,T<:AbstractFloat} =
    SoleDecisionTree(setup, T.(X), T.(y); kwargs...)

function SoleDecisionTree(
    setup::DecisionTreeSetup{L,T},
    X::AbstractMatrix,
    y::AbstractVector;
    w::Vector{T}=balance_weights(T, y),
    vnames::Vector{String}=defaultnames(size(X, 2)),
) where {L<:ClassificationLoss,T<:AbstractFloat}
    classlabels, y_coded = assign(y)
    SoleDecisionTree(
        setup,
        X isa Matrix{T} ? X : Matrix{T}(X),
        y_coded,
        w,
        vnames,
        classlabels
    )
end

function SoleDecisionTree(
    setup::DecisionTreeSetup{L,T},
    Xdf::AbstractDataFrame,
    y::AbstractVector;
    w::Vector{T}=balance_weights(T, y),
    vnames=names(Xdf)
) where {L<:ClassificationLoss,T<:AbstractFloat}
    classlabels, y_coded = assign(y)
    SoleDecisionTree(setup, Matrix{T}(Xdf), y_coded, w, vnames, classlabels)
end

@inline SoleDecisionTree(
    setup::DecisionTreeSetup{L,T},
    X::AbstractMatrix,
    y::AbstractVector;
    vnames::Vector{String}=defaultnames(size(X, 2)),
) where {L<:RegressionLoss,T<:AbstractFloat} =
    SoleDecisionTree(setup, X isa Matrix{T} ? X : Matrix{T}(X), Vector{T}(y), vnames)

@inline SoleDecisionTree(
    setup::DecisionTreeSetup{L,T},
    Xdf::AbstractDataFrame,
    y::AbstractVector;
    vnames=names(Xdf)
) where {L<:RegressionLoss,T<:AbstractFloat} =
    SoleDecisionTree(setup, Matrix{T}(Xdf), Vector{T}(y), vnames)
