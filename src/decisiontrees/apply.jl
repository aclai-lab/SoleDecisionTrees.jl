isatom(t::MetaGraph{R,G}, v::R) where {R<:Unsigned,G<:SimpleDiGraph} =
    t[v].data isa Atom

condition(t::MetaGraph{R,G}, v::R) where {R<:Unsigned,G<:SimpleDiGraph} =
    t[v].data.value

eachinstance(X::Matrix{T}) where {T<:Float} =
    (view(X, i, :) for i in axes(X, 1))

function predict_one(
    tree::MetaGraph{R,G},
    instance
) where {R<:Unsigned,G<:SimpleDiGraph}
    v = minimum(values(tree.vertex_labels))

    while isatom(tree, v)
        c = condition(tree, v)
        dir = instance[c.metacond.feature.i_variable] < c.threshold ?
            :left : :right
        v = only(n for n in outneighbor_labels(tree, v) if tree[v, n] == dir)
    end

    return outcome(tree[v].data)
end

@inline function apply_classifier(
    tree::MetaGraph{R,G},
    T::Type,
    X::AbstractMatrix
) where {R<:Unsigned,G<:SimpleDiGraph}
    X isa Matrix{T} || (X = Matrix{T}(X))

    predictions = Vector{String}(undef, size(X,1))

    Threads.@threads for i in axes(X, 1)
        predictions[i] = predict_one(tree, X[i,:])
    end

    return predictions
end

@inline function apply_regressor(
    tree::MetaGraph{R,G},
    T::Type,
    X::AbstractMatrix
) where {R<:Unsigned,G<:SimpleDiGraph}
    X isa Matrix{T} || (X = Matrix{T}(X))

    predictions = Vector{T}(undef, size(X,1))

    Threads.@threads for i in axes(X, 1)
        predictions[i] = predict_one(tree, X[i,:])
    end

    return predictions
end

apply(d::DecisionGraph{M,R,T}, args...) where{M<:Classifier,R,T} =
    apply_classifier(d.graph, T, args...)

apply(d::DecisionGraph{M,R,T}, args...) where{M<:Regressor,R,T} =
    apply_regressor(d.graph, T, args...)
