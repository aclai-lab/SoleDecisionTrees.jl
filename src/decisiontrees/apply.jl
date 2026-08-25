function apply(graph::MetaGraph{R}, x::SubArray{T}, dir::Vector{R}, idx::Vector{R}, i::R)::R where {R<:Unsigned,T<:Float}
    d = graph[i].data

    if d isa Atom{ConstantModel{R}}
        return d.value.outcome
    else
        dir[i] = x[d.value.metacond.feature.i_variable] < d.value.threshold ?
            R(1) : R(2)
        idx[i] = idx[i] == one(R) ?
            graph.graph.fadjlist[idx][dir+1] :
            graph.graph.fadjlist[idx][dir]
        apply(graph, x, dir, idx, i)
    end 
end

function apply(::Type{M}, graph::MetaGraph{R}, X::Matrix{T}, idx::R)::Vector{R} where {M<:Classifier, R<:Unsigned,T<:Float}
    nobs = size(X, 1)
    predictions = Vector{R}(undef, nobs)
    dir = Vector{R}(undef, nobs)
    idx = Vector{R}(undef, nobs)
    Threads.@threads for i in 1:nobs
        predictions[i] = apply(graph, view(X, i, :), dir, idx, i)
    end
    return predictions
end

# function apply(::Type{M}, graph::MetaGraph{R}, X::Matrix{T}, idx::R) where {M<:Regressor, R<:Unsigned,T<:Float}
#     nobs = size(X, 1)
#     predictions = Array{T}(undef, nobs)
#     for i in 1:nobs
#         predictions[i] = apply(graph, view(X, i, :), idx)
#     end
#     return predictions
# end

function apply(d::DecisionGraph{M,R,T}, X::Matrix{T}) where {M<:AbstractMethod,R<:Unsigned,T<:Float}
    apply(d.graph.graph_data, d.graph, X, one(R))
end
