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

function SoleDecisionTree(
    setup::DecisionTreeSetup{L,T},
    X::Matrix{T},
    y::Vector{Int},
    w::Vector{T},
    vnames::Vector{String},
    classlabels::Vector{String}
) where {L<:ClassificationLoss,T<:AbstractFloat}
    nobs, nfeats = check_data(L, X, y, vnames, classlabels)
    buffer = ClassificationBuffer{L,T}(nobs, length(classlabels))
    node = BufferNode{T}(trues(nfeats), 1:nobs, 0)
    nodes, stack, id = init(node)

    @inbounds while length(stack) > 0
        node, parent, side = pop!(stack)
        node.node_id = id += 1

        is_node = split!(nodes, setup, buffer, node, X, y, w, classlabels)

        nodes[parent, id] = side

        if is_node
            fork!(node)
            push!(stack, (node.r, id, :right))
            push!(stack, (node.l, id, :left))
        end
    end

    return SoleDecisionTree(
        setup,
        DecisionGraph{L,T}(nodes, vnames, classlabels)
    )
end

function SoleDecisionTree(
    setup::DecisionTreeSetup{L,T},
    X::Matrix{T},
    y::Vector{T},
    vnames::Vector{String}
) where {L<:RegressionLoss,T<:AbstractFloat}
    nobs, nfeats = check_data(L, X, y, vnames)
    buffer = RegressionBuffer{L,T}(nobs)
    node = BufferNode{T}(trues(nfeats), 1:nobs, 0)
    nodes, stack, id = init(node)

    @inbounds while length(stack) > 0
        node, parent, side = pop!(stack)
        node.node_id = id += 1

        is_node = split!(nodes, setup, buffer, node, X, y)

        nodes[parent, id] = side

        if is_node
            fork!(node)
            push!(stack, (node.r, id, :right))
            push!(stack, (node.l, id, :left))
        end
    end

    return SoleDecisionTree(
        setup,
        DecisionGraph{L,T}(nodes, vnames)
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

# ---------------------------------------------------------------------------------------- #
#                                    input preparation                                     #
# ---------------------------------------------------------------------------------------- #
# map categorical labels onto integers
# sort classlabels
function assign(y::AbstractVector{S}) where {S}
    classlabels = sort!(unique(y))
    dict = Dict{S,Int}(v => i for (i, v) in enumerate(classlabels))
    return string.(classlabels), [dict[t] for t in y]
end

# compute class-balancing weights for the encoded labels `y`.
function balance_weights(
    ::Type{T},
    y::Vector{Int}
) where {T<:AbstractFloat}
    counts = countmap(y)
    nclasses = length(counts)
    n = length(y)
    target = T(n / nclasses)

    return [target / k for (_, k) in counts]
end

function balance_weights(
    ::Type{T},
    y::AbstractVector{S}
) where {S,T<:AbstractFloat}
    _, y_coded = assign(y)
    counts = countmap(y_coded)
    nclasses = length(counts)
    n = length(y_coded)
    target = T(n / nclasses)

    return [target / k for (_, k) in counts]
end

# choose the right data structure depending on loss function abstract supertype
# TODO add output eltype(X) for catching Modal
# TODO add methods for evotrees and Perrotta's solvers 
# buffertype(::Type{<:ClassificationLoss}) = ClassificationBuffer
# buffertype(::Type{<:RegressionLoss}) = RegressionBuffer
# TODO could be interesting, but since input parameters are different,
# and we expect do be hard as we put other models,
# we stick with specialized fits, that call its own buffer method for now.

function check_data(
    ::Type{L},
    X::Matrix{T},
    y::Vector{Int},
    vnames::Vector{String},
    classlabels::Vector{String}
) where {L<:ClassificationLoss,T<:AbstractFloat}
    nobs, nfeats = size(X)
    nclasses = length(classlabels)

    @assert length(y) == nobs "X and y dimension mismatch."
    @assert length(vnames) == nfeats "X and vnames dimension mismatch."
    check_missing(X, y)

    (L === DKM || L === Hellinger) &&
        @assert nclasses == 2 "$L is defined for two-class problems only."
    return nobs, nfeats
end

function check_data(
    ::Type{L},
    X::Matrix{T},
    y::Vector{T},
    vnames::Vector{String}
) where {L<:RegressionLoss,T<:AbstractFloat}
    nobs, nfeats = size(X)
    @assert length(y) == nobs "X and y dimension mismatch."
    @assert length(vnames) == nfeats "X and vnames dimension mismatch."

    L === Gamma && @assert all(y .> 0)
        "Gamma requires strictly positive targets."
    L === Poisson && @assert all(y .≥ 0)
        "Poisson requires non-negative targets."
    L <: Tweedie && begin
        @assert all(y .≥ 0) "Tweedie requires non-negative targets."
    end

    check_missing(X, y)

    return nobs, nfeats
end

function check_missing(
    X::Matrix{T},
    y::Vector{<:Union{Int,T}}
) where {T<:AbstractFloat}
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
    root::BufferNode{T}
) where {T<:AbstractFloat}
    return make_tree_graph(T),
        Tuple{BufferNode{T},Int,Symbol}[(root, 1, :root)], 0
end
