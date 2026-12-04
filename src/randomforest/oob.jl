# ---------------------------------------------------------------------------------------- #
#                                    out-of-bag structs                                    #
# ---------------------------------------------------------------------------------------- #
"""
    OOBClassification{T}

Out-of-bag estimate of a classification forest (Breiman, 1996b; Breiman, 2001): each
training sample is predicted only by the trees whose bootstrap sample left it out.

# Fields
- `proba::Matrix{T}`: `nobs × nclasses` out-of-bag class probabilities: the fraction of
  out-of-bag votes (hard voting) or the mean leaf distribution (soft voting).
- `prediction::Vector{Int}`: out-of-bag predicted class, `0` for a sample that was
  never out of bag.
- `noob::Vector{Int}`: number of trees for which each sample was out of bag.
- `error::T`: misclassification rate over the samples out of bag at least
  once.
- `classerror::Vector{T}`: the same rate within each true class, as Breiman's
  code and R report it.
- `confusion::Matrix{Int}`: `nclasses × nclasses` confusion matrix, rows true class
  and columns predicted class.
- `voting::Symbol`: `:hard` or `:soft`.
"""
struct OOBClassification{T<:AbstractFloat}
    proba::Matrix{T}
    prediction::Vector{Int}
    noob::Vector{Int}
    error::T
    classerror::Vector{T}
    confusion::Matrix{Int}
    voting::Type{<:AbstractVoting}
end

# empty result, for a forest fitted with `oob_score=false`
OOBClassification{T}() where {T<:AbstractFloat} = OOBClassification{T}(
    Matrix{T}(undef, 0, 0), Int[], Int[], T(NaN), T[], Matrix{Int}(undef, 0, 0), Hard)

"""
    OOBRegression{T}

Out-of-bag estimate of a regression forest.

# Fields
- `prediction::Vector{T}`: mean prediction of the trees for which each sample was
  out of bag, `NaN` for a sample that never was.
- `noob::Vector{Int}`: number of trees for which each sample was out of bag.
- `mse::T`: mean squared error over the samples out of bag at least once.
- `rsq::T`: `1 - mse / var(y)`, the "% variance explained" of R's
  `randomForest`, with the variance taken over the same samples.
"""
struct OOBRegression{T<:AbstractFloat}
    prediction::Vector{T}
    noob::Vector{Int}
    mse::T
    rsq::T
end

# empty result, for a forest fitted with `oob_score=false`
OOBRegression{T}() where {T<:AbstractFloat} = OOBRegression{T}(T[], Int[], T(NaN), T(NaN))

# ---------------------------------------------------------------------------------------- #
#                                   out-of-bag prediction                                  #
# ---------------------------------------------------------------------------------------- #
# out-of-bag accumulation is parallel over trees, each task with its own accumulators,
# since the out-of-bag rows of different trees overlap. the trees are split into a
# fixed number of chunks, whatever the number of threads, so the floating-point sums,
# and with them the results, are the same on any machine.
const TreeChunks = 16

"""
    oob_predict(rf::SoleRandomForest, X, y; voting=:hard)

Out-of-bag estimate of `rf` on its training data `X`, `y` (the same rows, in the
same order, as at the fit): every sample is predicted only by the trees that did
not see it (Breiman, 1996b). Returns an [`OOBClassification`](@ref) or an
[`OOBRegression`](@ref); with `oob_score=true` the setup computes the hard-voting
one during the fit and stores it in `rf.oob`.

The trees' bootstrap samples are recomputed from their seeds, so nothing beyond
the forest itself needs to be kept from the fit. Requires `bootstrap=true`.
"""
function oob_predict(
    rf::SoleRandomForest{L,T},
    X::AbstractMatrix{T},
    y::AbstractVector{Int},
    idxs::Matrix{Int},
    voting::Type{<:AbstractVoting},
    nobs::Int
) where {L<:ClassificationLoss,T<:AbstractFloat}
    isone(rf.setup.bootstrap) && throw(ArgumentError(
        "out-of-bag estimates need bootstrap=true."))

    nclasses = length(rf.classlabels)

    parts = chunkedtrees(length(rf.forest)) do chunk
        scores, noob, mask = zeros(T, nclasses, nobs), zeros(Int, nobs), falses(nobs)
        for c in chunk
            rows = view(idxs, :, c)
            inbag!(mask, rows)
            oobscores!(voting, scores, noob, rf.forest[c], X, y, rows, mask)
        end
        scores, noob
    end

    scores, noob = sum(first, parts), sum(last, parts)

    proba = zeros(T, nobs, nclasses)
    prediction = zeros(Int, nobs)
    confusion = zeros(Int, nclasses, nclasses)
    @inbounds for i in 1:nobs
        noob[i] === 0 && continue
        for c in 1:nclasses
            proba[i, c] = scores[c, i] / noob[i]
        end
        prediction[i] = argmax(@view scores[:, i])
        confusion[y[i], prediction[i]] += 1
    end
    covered = sum(confusion)
    err = covered === 0 ? NaN : 1 - sum(confusion[c, c] for c in 1:nclasses) / covered
    classerror = [
        (s = sum(@view confusion[c, :])) == 0 ? NaN : 1 - confusion[c, c] / s
        for c in 1:nclasses
    ]
    return OOBClassification{T}(proba, prediction, noob, err, classerror, confusion, voting)
end

function oob_predict(
    rf::SoleRandomForest{L,T},
    X::AbstractMatrix,
    y::AbstractVector,
    idxs::Matrix{Int},
    nobs::Int
) where {L<:RegressionLoss,T<:AbstractFloat}
    isone(rf.setup.bootstrap) && throw(ArgumentError(
        "out-of-bag estimates need bootstrap=true."))

    parts = chunkedtrees(length(rf.forest)) do chunk
        sums, noob, mask = zeros(T, nobs), zeros(Int, nobs), falses(nobs)
        for c in chunk
            inbag!(mask, idxs[:,c])
            @inbounds for i in axes(X, 1)
                mask[i] && continue
                sums[i] += apply(rf.forest[c], 1, @view X[i, :])
                noob[i] += 1
            end
        end
        sums, noob
    end
    sums, noob = sum(first, parts), sum(last, parts)

    prediction = fill(T(NaN), nobs)
    sse = zero(T)
    sy = zero(T)
    syy = zero(T)
    covered = 0

    @inbounds for i in 1:nobs
        noob[i] == 0 && continue
        prediction[i] = sums[i] / noob[i]
        sse += (T(prediction[i]) - y[i])^2
        sy += y[i]
        syy += T(y[i])^2
        covered += 1
    end

    mse = covered === 0 ? NaN : sse / covered
    vary = covered === 0 ? NaN : syy / covered - (sy / covered)^2

    return OOBRegression{T}(prediction, noob, mse, 1 - mse / vary)
end

# ---------------------------------------------------------------------------------------- #
#                                          utils                                           #
# ---------------------------------------------------------------------------------------- #
function chunkedtrees(f, ntrees::Int)
    nchunks = min(TreeChunks, ntrees)
    chunks = collect(Iterators.partition(1:ntrees, cld(ntrees, nchunks)))
    tasks = [Threads.@spawn f(chunk) for chunk in chunks]
    return fetch.(tasks)
end

# mark in `mask` the rows tree `t` was grown on
function inbag!(mask::BitVector, idxs::AbstractVector{<:Int})
    fill!(mask, false)

    @inbounds for i in idxs
        mask[i] = true
    end

    return mask
end

# walk one sample down `tree` from the root and return the leaf vertex it lands in:
# the same walk as `apply`, which returns the leaf's outcome instead
function leafof(
    tree::MetaGraph{<:Int,<:SimpleGraph},
    instance::SubArray{T,1}
) where {T<:AbstractFloat}
    fadjlist = tree.graph.fadjlist
    v = 1
    @inbounds while true
        adj = fadjlist[v]
        length(adj) == 1 && return v
        node = tree[v]
        v = adj[instance[node.feature] < node.threshold ? 2 : 3]
    end
end

# hard voting: each out-of-bag sample gets one vote, for the class of its leaf
function oobscores!(
    ::Type{Hard},
    scores::Matrix{T},
    noob::Vector{Int},
    tree::MetaGraph{<:Int,<:SimpleGraph},
    X::AbstractMatrix{T},
    ::AbstractVector{Int},
    ::AbstractVector{Int},
    inbag::BitVector
) where {T<:AbstractFloat}
    @inbounds for i in axes(X, 1)
        inbag[i] && continue
        scores[Int(apply(tree, 1, @view X[i, :])), i] += one(T)
        noob[i] += 1
    end
    return scores, noob
end

# soft voting: each out-of-bag sample adds the class frequencies of its leaf. Trees do
# not store them, so they are rebuilt from `rows`, the rows the tree was grown on
# (duplicates included, so each leaf sees the same samples as at the fit). Vertex
# codes equal vertex labels, so a leaf's vertex indexes the columns of `counts`.
function oobscores!(
    ::Type{Soft},
    scores::Matrix{T},
    noob::Vector{Int},
    tree::MetaGraph{<:Int,<:SimpleGraph},
    X::AbstractMatrix{T},
    y::AbstractVector{Int},
    rows::AbstractVector{Int},
    inbag::BitVector
) where {T<:AbstractFloat}
    nclasses = size(scores, 1)
    counts = zeros(Int, nclasses, Graphs.nv(tree.graph))

    @inbounds for r in rows
        counts[y[r], leafof(tree, @view X[r, :])] += 1
    end

    @inbounds for i in axes(X, 1)
        inbag[i] && continue
        leaf = leafof(tree, @view X[i, :])
        total = sum(@view counts[:, leaf])
        for c in 1:nclasses
            scores[c, i] += T(counts[c, leaf] / total)
        end
        noob[i] += 1
    end
    return scores, noob
end
