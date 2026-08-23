isatom(t::MetaGraph{R,G}, v::R) where {R<:Unsigned,G<:SimpleDiGraph} =
    t[v].data isa Atom

condition(t::MetaGraph{R,G}, v::R) where {R<:Unsigned,G<:SimpleDiGraph} =
    t[v].data.value

eachinstance(X::Matrix{T}) where {T<:Float} =
    (view(X, i, :) for i in axes(X, 1))

function apply(
    tree::MetaGraph{R,G},
    v::R,
    instance::Vector{T}
) where {R<:Unsigned,G<:SimpleDiGraph,T<:Float}

    if tree[v].data isa ConstantModel
        return outcome(tree[v].data)
    else
        c = condition(tree, v)
        dir = instance[c.metacond.feature.i_variable] < c.threshold ?
            1 : 2
        v = v == one(R) ?
            tree.graph.fadjlist[v][dir+1] :
            tree.graph.fadjlist[v][dir]

        apply(tree, v, instance)
    end
end

@inline function apply_classifier(
    tree::MetaGraph{R,G},
    X::Matrix{T}
) where {R<:Unsigned,G<:SimpleDiGraph,T<:Float}
    X isa Matrix{T} || (X = Matrix{T}(X))

    predictions = Vector{String}(undef, size(X,1))

    Threads.@threads for i in axes(X, 1)
        predictions[i] = apply(tree, one(R), X[i,:])
    end

    return predictions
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
