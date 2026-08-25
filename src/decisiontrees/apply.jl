function apply(
    tree::MetaGraph{R,G},
    v::R,
    instance::Vector{T}
) where {R<:Unsigned,G<:SimpleGraph,T<:Float}
    while length(tree.graph.fadjlist[v]) > 1 
        c = tree[v].data.value
        dir = instance[c.metacond.feature.i_variable] < c.threshold ?
            1 : 2
        v = tree.graph.fadjlist[v][dir+1]
    end

    return tree[v].data.value.outcome
end

function apply(
    ::Type{M},
    tree::MetaGraph{R,G},
    X::Matrix{T}
) where {M<:Classifier,R<:Unsigned,G<:SimpleGraph,T<:Float}
    X isa Matrix{T} || (X = Matrix{T}(X))

    predictions = Vector{String}(undef, size(X,1))

    Threads.@threads for i in axes(X, 1)
        predictions[i] = apply(tree, one(R), X[i, :])
    end

    return predictions
end

function apply(
    ::Type{M},
    tree::MetaGraph{R,G},
    X::Matrix{T}
) where {M<:Regressor,R<:Unsigned,G<:SimpleGraph,T<:Float}
    X isa Matrix{T} || (X = Matrix{T}(X))

    predictions = Vector{T}(undef, size(X,1))

    Threads.@threads for i in axes(X, 1)
        predictions[i] = apply(tree,  one(R), X[i,:])
    end

    return predictions
end

apply(d::DecisionGraph{M,R,T}, args...) where{M,R,T} =
    apply(M, d.graph, args...)

