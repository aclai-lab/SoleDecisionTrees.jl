# ---------------------------------------------------------------------------------------- #
#                                split decision classifier                                 #
# ---------------------------------------------------------------------------------------- #
# Decide what node `id` becomes: a leaf, or a split on one feature.
#
# 1. Weigh the node's classes (`summarize!`). The majority class is the leaf
#    prediction, and `impurity` is the weighted impurity of the node.
# 2. If a stopping rule fires (too few samples, `max_depth` reached, node already
#    pure), store a leaf and return 0.
# 3. For each feature drawn by `fs` (`fs.mtry` of them, more while no valid split
#    has been found), sort the node's rows by that feature and sweep the thresholds
#    from left to right. Rows move from the right class counts (`ncr`) to the left
#    ones (`ncl`) one block of equal values at a time, so every candidate split is
#    scored in O(nclasses) without recounting. A candidate must beat the best so far
#    by more than `eps(T)`, so on a tie the first split found is kept.
# 4. If the best split decreases the impurity by less than `min_purity_increase`
#    per unit of weight, store a leaf and return 0. Otherwise reorder the node's
#    rows so the left ones come first (`partition!`), store the split, and return
#    the number of rows that go left.
function split!(
    nodes::MetaGraph,
    setup::DecisionTreeSetup{L,T},
    buffer::ClassificationBuffer{L,T},
    node::BufferNode,
    id::Int,
    X::AbstractMatrix{T},
    y::AbstractVector{Int},
    w::Vector{T},
    classlabels::Vector{String},
    fs::FeatureSampler,
    nfeats::Int,
    rng::AbstractRNG
)::Int where {L<:ClassificationLoss,T<:AbstractFloat}
    nsamples = length(node.region)
    nt = summarize!(buffer, node, y, w)
    
    prediction = argmax(buffer.nc)
    impurity = nt * noderisk(L, buffer.nc, nt)

    # leaf conditions
    if (
        setup.min_samples_leaf * 2 > nsamples ||
        setup.min_samples_split > nsamples ||
        setup.max_depth ≤ node.depth ||
        buffer.nc[prediction] == nt
    )
        nodes[id] = Node(prediction, node.depth, impurity)
        return 0
    end

    # `best_purity` ranks candidate splits on the loss's own scale; `best_gain`
    # is the same split's score on the impurity scale, for `min_purity_increase`
    best_purity = typemin(T)
    best_gain = typemin(T)
    best_feature = 0
    threshold_lo = threshold_hi = first(X)

    visited = 0
    # try `mtry` features, then keep drawing until a valid split is found; stop after
    # every feature: a node whose features are all constant has no split
    while (visited < fs.mtry || best_feature === 0) && visited < nfeats
        visited += 1
        feature = drawfeature!(fs, visited, rng)
        # copy the feature's values into `Xf` and reset the counts: all rows start
        # on the right. then sort `Xf`, and the node's row indices with it
        gatherfeature!(buffer, X, node.region, feature)
        q_bi_sort!(buffer.Xf, buffer.idxs, 1, nsamples, node.region.start - 1)

        @inbounds for (i,r) in enumerate(node.region)
            buffer.yf[i] = y[buffer.idxs[r]]
        end

        hi = 0
        nl, nr = zero(T), nt
        last_f = first(buffer.Xf)

        # sweep the sorted values. `lo:hi` is the next block of equal values: a
        # threshold can only fall between two distinct values, so rows `1:lo-1`
        # are on the left and the block, with everything after it, on the right
        while hi < nsamples
            lo = hi + 1
            curr_f = buffer.Xf[lo]
            hi = (
                if lo < nsamples && curr_f == buffer.Xf[lo + 1]
                    searchsortedlast(
                        buffer.Xf,
                        curr_f,
                        lo,
                        nsamples,
                        Base.Order.Forward
                    )
                else
                    lo
                end
            )

            # score the split before the block, if both sides are large enough.
            # the threshold lies between `last_f` (left) and `curr_f` (right)
            if lo - 1 ≥ setup.min_samples_leaf &&
                    nsamples - (lo - 1) ≥ setup.min_samples_leaf
                purity = nodescore(L, buffer.ncl, buffer.ncr, nl, nr)
                if purity > best_purity + eps(T)
                    threshold_lo = last_f
                    threshold_hi = curr_f
                    best_purity = purity
                    best_gain = gain(L, purity, buffer.ncl, buffer.ncr, nl, nr)
                    best_feature = feature
                end
            end

            # move the block to the left: subtract it from the right counts or,
            # when the block is larger than what stays on the right, recount the
            # right from scratch, which is cheaper. the left counts follow as
            # node counts minus right counts
            if (hi << 1) < nsamples + lo
                @inbounds for i in lo:hi
                    idx = buffer.yf[i]
                    buffer.ncr[idx] -= w[idx]
                end
            else
                fill!(buffer.ncr, zero(T))
                @inbounds for i in (hi + 1):nsamples
                    idx = buffer.yf[i]
                    buffer.ncr[idx] += w[idx]
                end
            end

            nr = zero(T)
            @inbounds for lab in 1:length(classlabels)
                nr += buffer.ncr[lab]
                buffer.ncl[lab] = buffer.nc[lab] - buffer.ncr[lab]
            end

            nl = nt - nr
            last_f = curr_f
        end
    end

    # keep the split only if it removes enough impurity (`best_gain` is minus the
    # children's impurity, so `best_gain + impurity` is the decrease). no valid split
    # leaves `best_gain` at `typemin`, which also makes the node a leaf
    @inbounds if (best_gain + impurity < setup.min_purity_increase * nt)
        nodes[id] = Node(prediction, node.depth, impurity)

        return 0
    else
        # `Xf` holds the last feature swept: reload the best one, in the current
        # order of the rows, then move the rows with value ≤ `threshold_lo` first.
        # the stored threshold is the midpoint between the two values around it
        @inbounds for i in 1:nsamples
            buffer.Xf[i] = X[buffer.idxs[i + node.region.start - 1], best_feature]
        end

        threshold = (threshold_lo + threshold_hi) / T(2)

        split_at = partition!(
            buffer.Xf,
            buffer.idxs,
            threshold_lo,
            node.region
        )

        nodes[id] = Node(
            best_feature,
            threshold,
            node.depth,
            impurity
        )
    end

    return split_at
end

# ---------------------------------------------------------------------------------------- #
#                                         utils                                            #
# ---------------------------------------------------------------------------------------- #
# Hoare partition of the node's rows around `pivot`: rows whose value in `Xf` is
# ≤ `pivot` are moved before the others, in `Xf` and in `idxs` together. Returns the
# number of rows on the left. `pivot` is a value present in `Xf` with values above it,
# so both inner loops stop inside the region.
@inline function partition!(
    Xf::Vector{T},
    idxs::Vector{Int},
    pivot::T,
    region::UnitRange{Int}
)::Int where {T<:AbstractFloat}
    i, j = zero(Int), Int(length(region)) + 1
    r = first(region) - 1

    @inbounds while true
        i += 1
        while Xf[i] ≤ pivot
            i += 1
        end

        j -= 1
        while Xf[j] > pivot
            j -= 1
        end

        i ≥ j && return j

        Xf[i], Xf[j] = Xf[j], Xf[i]
        idxs[r+i], idxs[r+j] = idxs[r+j], idxs[r+i]
    end
end

# fill `buffer.nc` with the total weight of each class in the node, and return the
# node's total weight
function summarize!(
    buffer::ClassificationBuffer{L,T},
    node::BufferNode,
    y::AbstractVector{Int},
    w::Vector{T}
) where {L,T<:AbstractFloat}
    fill!(buffer.nc, zero(T))
    @inbounds for i in node.region
        idx = y[buffer.idxs[i]]
        buffer.nc[idx] += w[idx]
    end
    return sum(buffer.nc)
end
