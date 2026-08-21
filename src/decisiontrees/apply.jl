isatom(t::MetaGraph{R,G}, v::Int) where {R,G} =
    isatom(t, R(v))
isatom(t::MetaGraph{R,G}, v::R) where {R,G} =
    t[v] isa Node{R,<:Float,<:Atom}

condition(t::MetaGraph{R,G}, v::Int) where {R,G} =
    condition(t, R(v))
condition(t::MetaGraph{R,G}, v::R) where {R,G} =
    t[v].data.value

eachinstance(X::Matrix{T}) where {T<:Float} =
    (view(X, i, :) for i in axes(X, 1))

function predict_one(
    tree::MetaGraph{R,G},
    instance
) where {R,G}
    v = minimum(values(tree.vertex_labels))

    while isatom(tree, v)
        c = condition(tree, v)
        dir = instance[c.metacond.feature.i_variable] < c.threshold ?
            :left : :right
        v = only(n for n in outneighbor_labels(tree, v) if tree[v, n] == dir)
    end

    return outcome(tree[v].data)
end

@inline function apply(
    tree::MetaGraph{R,G},
    T::Type,
    X::AbstractMatrix
) where {R,G}
    X isa Matrix{T} || (X = Matrix{T}(X))
    [predict_one(tree, instance) for instance in eachinstance(X)]
end

apply(d::DecisionGraph{R,T}, args...) where{R,T} = apply(d.graph, T, args...)
