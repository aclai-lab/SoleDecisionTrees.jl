# ---------------------------------------------------------------------------------------- #
#                                split decision regressor                                  #
# ---------------------------------------------------------------------------------------- #
# Decide what node `id` becomes: a leaf, or a split on one feature. The same scheme
# as the classification `split!`, with sums of targets in place of class counts.
#
# 1. Copy and normalise the node's targets (`summarize!`). Their mean is the leaf
#    prediction, and `impurity` is the node's risk in the units of the target.
# 2. If a stopping rule fires (too few samples, `max_depth` reached, risk
#    negligible, or all targets equal), store a leaf and return 0.
# 3. For each feature drawn by `fs` (`fs.mtry` of them, more while no valid split
#    has been found), sort the node's rows by that feature and sweep the thresholds
#    from left to right, keeping the running sums of the targets on each side
#    (`lsum`, `rsum`). The loss scores every candidate from those sums alone
#    (`splitscore`), so each one costs O(1).
# 4. If the best split decreases the risk by less than `min_purity_increase` per
#    observation, store a leaf and return 0. Otherwise reorder the node's rows so
#    the left ones come first (`partition!`), store the split, and return the
#    number of rows that go left.
function split!(
    nodes::MetaGraph,
    setup::DecisionTreeSetup{L,T},
    buffer::RegressionBuffer,
    node::BufferNode,
    id::Int,
    X::AbstractMatrix{T},
    y::AbstractVector{T},
    fs::FeatureSampler,
    nfeats::Int,
    rng::AbstractRNG
) where {L<:RegressionLoss,T<:AbstractFloat}
    nsamples = length(node.region)
    shift, scale, tsum, tssq, tabs = summarize!(buffer, node, y, nsamples)

    # the sums are over the normalised targets z = (y - shift) / scale (see
    # `targetshift`); risks and scores are on the scale of z, and `rscale`
    # converts them back to the units of the target
    prediction = shift + scale * (tsum / nsamples)
    risk = noderisk(L, tsum, tssq, nsamples)
    rscale = riskscale(L, scale)
    impurity = rscale * risk
    tol = splittol(L, tabs)

    if (
        setup.min_samples_leaf * 2 > nsamples ||
        setup.min_samples_split > nsamples ||
        setup.max_depth ≤ node.depth ||
        risk < nsamples * riskfloor(L, T) ||
        isconstant(buffer.yf, nsamples)
    )
        nodes[id] = Node(prediction, node.depth, impurity)
        return 0
    end

    best_purity = typemin(T)
    best_feature = 0
    threshold_lo = threshold_hi = first(X) # zero(T)

    visited = 0
    # try `mtry` features, then keep drawing until a valid split is found; stop after
    # every feature: a node whose features are all constant has no split
    while (visited < fs.mtry || best_feature === 0) && visited < nfeats
        visited += 1
        feature = drawfeature!(fs, visited, rng)
        # copy the feature's values into `Xf` and sort them, with the node's row
        # indices, then reload the normalised targets in the sorted order
        gatherfeature!(buffer, X, node.region, feature)
        q_bi_sort!(buffer.Xf, buffer.idxs, 1, nsamples, node.region.start - 1)

        @inbounds for (i, r) in enumerate(node.region)
            buffer.yf[i] = (y[buffer.idxs[r]] - shift) / scale
        end

        rsum = tsum
        lsum = zero(T)
        hi = 0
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

            nl = lo - 1
            nr = nsamples - nl

            # score the split before the block, if both sides are large enough.
            # the threshold lies between `last_f` (left) and `curr_f` (right);
            # `tol` keeps rounding noise from replacing an equally good split
            if nl ≥ setup.min_samples_leaf && nr ≥ setup.min_samples_leaf
                purity = splitscore(L, lsum, rsum, nl, nr, tsum, nsamples)

                if purity > best_purity + tol
                    threshold_lo = last_f
                    threshold_hi = curr_f
                    best_purity = purity
                    best_feature = feature
                end
            end

            # move the block to the left: subtract it from `rsum` or, when the
            # block is larger than what stays on the right, resum the right from
            # scratch, which is cheaper and does not accumulate rounding error
            if (hi << 1) < nsamples + lo
                @inbounds @simd for i in lo:hi
                    rsum -= buffer.yf[i]
                end
            else
                rsum = zero(T)
                @inbounds @simd for i in (hi + 1):nsamples
                    rsum += buffer.yf[i]
                end
            end

            lsum = tsum - rsum
            last_f = curr_f
        end
    end

    # keep the split only if the risk it removes, in the units of the target, is
    # large enough. no valid split leaves `best_purity` at `typemin`, which also
    # makes the node a leaf
    @inbounds if (rscale * best_purity < setup.min_purity_increase * nsamples)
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
# true when the first `n` targets are all equal, i.e. the node is pure. this is
# checked exactly rather than through the risk, because the risk is built from
# rounded sums and need not be exactly zero for a pure node, so no fixed
# tolerance can tell a pure node apart. equal targets normalise to equal z.
@inline function isconstant(yf::Vector{T}, n::Int) where {T<:AbstractFloat}
    y1 = yf[1]
    @inbounds for i in 2:n
        yf[i] == y1 || return false
    end
    return true
end

# copy the node's targets into `buffer.yf`, normalised to z = (y - shift) / scale
# (`targetshift` and `targetscale` of the node mean), and return the shift and
# scale with the sums of the z, of their risk terms and of their magnitudes
function summarize!(
    buffer::RegressionBuffer{L,T},
    node::BufferNode,
    y::AbstractVector{T},
    nsamples::Int
) where {L<:RegressionLoss,T<:AbstractFloat}
    @inbounds for (i, r) in enumerate(node.region)
        buffer.yf[i] = y[buffer.idxs[r]]
    end

    m = sum(view(buffer.yf, 1:nsamples)) / nsamples
    shift = targetshift(L, m)
    scale = targetscale(L, m)
    tsum = tssq = tabs = zero(T)
    @inbounds for i in 1:nsamples
        z = (buffer.yf[i] - shift) / scale
        buffer.yf[i] = z
        tsum += z
        tssq += riskterm(L, z)
        tabs += abs(z)
    end

    return shift, scale, tsum, tssq, tabs
end
