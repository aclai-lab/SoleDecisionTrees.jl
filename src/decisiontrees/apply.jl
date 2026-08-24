# ---------------------------------------------------------------------------- #
#                         buffer structure for apply                           #
# ---------------------------------------------------------------------------- #
mutable struct BufferPredictions{S,T<:Float,R<:Unsigned}
    predictions::Vector{S}
    v::Union{Nothing,R}
    c::ScalarCondition{T}

    function BufferPredictions{S,T}(
        nobs::R,
        v::R
        # c::ScalarCondition{T},
        # dir::Int
    ) where {S,T<:Float,R<:Unsigned}
        new{S,T,R}(
            Vector{S}(undef, nobs),
            v
        )
    end
end

# ---------------------------------------------------------------------------- #
#                                   utils                                      #
# ---------------------------------------------------------------------------- #
isatom(t::MetaGraph{R,G}, v::R) where {R<:Unsigned,G<:SimpleDiGraph} =
    t[v].data isa Atom

condition(t::MetaGraph{R,G}, v::R) where {R<:Unsigned,G<:SimpleDiGraph} =
    t[v].data.value

eachinstance(X::Matrix{T}) where {T<:Float} =
    (view(X, i, :) for i in axes(X, 1))

# ---------------------------------------------------------------------------- #
#                                   apply                                      #
# ---------------------------------------------------------------------------- #
function apply!(d::ConstantModel, ::Vector{T}) where T
    return outcome(d)
end

function apply!(d::ScalarCondition, instance::Vector{T}) where T
    c = d.value
    return instance[c.metacond.feature.i_variable] < c.threshold ? 1 : 2
end

function apply!(
    tree::MetaGraph{R,G},
    buffer_preds::BufferPredictions{S},
    idx::Int,
    instance::Vector{T}
) where {R<:Unsigned,G<:SimpleDiGraph,T<:Float,S}
    if tree[buffer_preds.v].data isa ConstantModel
        buffer_preds.predictions[idx] = outcome(tree[buffer_preds.v].data)
        return nothing
    else
        buffer_preds.c = condition(tree, buffer_preds.v)
        dir = instance[buffer_preds.c.metacond.feature.i_variable] < buffer_preds.c.threshold ?
            1 : 2
        buffer_preds.v = buffer_preds.v == one(R) ?
            tree.graph.fadjlist[buffer_preds.v][dir+1] :
            tree.graph.fadjlist[buffer_preds.v][dir]
        apply!(tree, buffer_preds, idx, instance)
    end
end

@inline function apply_classifier(
    tree::MetaGraph{R,G},
    X::Matrix{T}
) where {R<:Unsigned,G<:SimpleDiGraph,T<:Float}
    nobs = R.(size(X, 1))
    buffer_preds = BufferPredictions{String,T}(nobs, one(R))

    # predictions = Vector{String}(undef, size(X,1))

    # Threads.@threads for idx in 1:nobs
    for idx in 1:nobs
        buffer_preds.v = one(R)
        # predictions[i] = apply(tree, one(R), X[i,:])
        apply!(tree, buffer_preds, idx, X[idx,:])
    end

    return buffer_preds.predictions
end

@inline function apply_regressor(
    tree::MetaGraph{R,G},
    X::Matrix{T}
) where {R<:Unsigned,G<:SimpleDiGraph,T<:Float}
    X isa Matrix{T} || (X = Matrix{T}(X))

    predictions = Vector{T}(undef, size(X,1))

    Threads.@threads for i in axes(X, 1)
        predictions[i] = apply(tree,  one(R), X[i,:])
    end

    return predictions
end

apply(d::DecisionGraph{M,R,T}, args...) where{M<:Classifier,R,T} =
    apply_classifier(d.graph, args...)

apply(d::DecisionGraph{M,R,T}, args...) where{M<:Regressor,R,T} =
    apply_regressor(d.graph, args...)
