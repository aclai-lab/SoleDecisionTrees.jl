# ---------------------------------------------------------------------------- #
#                       apply graph walking (SAT strategies)                   #
# ---------------------------------------------------------------------------- #
# a SAT-grown tree is written with the same `Node`, `MetaGraph` and edge
# conventions as a heuristic one (see `sat_step!`), so it is walked by the
# very same `apply(tree, v, instance)` method in `decisiontrees/apply.jl`;
# only the classification-vs-loss dispatch on `L` needs a new method.
function apply(
    ::Type{L},
    tree::MetaGraph{R,G},
    X::Matrix{T}
) where {L<:SATStrategy,R<:Unsigned,T<:AbstractFloat,G<:SimpleGraph}
    predictions = Vector{R}(undef, size(X, 1))

    for i in axes(X, 1)
        predictions[i] = R(apply(tree, one(R), @view X[i, :]))
    end

    return predictions
end
