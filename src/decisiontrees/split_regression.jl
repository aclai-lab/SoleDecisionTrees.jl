# ---------------------------------------------------------------------------------------- #
#                                split decision regressor                                  #
# ---------------------------------------------------------------------------------------- #
function split!(
    nodes::MetaGraph,
    config::DecisionTreeSetup{L,T},
    buffer::RegressionBuffer,
    node::BufferNode,
    id::Int,
    X::Matrix{T},
    y::Vector{T}
) where {L<:RegressionLoss,T<:AbstractFloat}
    nsamples = length(node.region)
    tsum, tssq = summarize!(buffer, node, y, nsamples)

    prediction = tsum / nsamples
    impurity = noderisk(L, tsum, tssq, nsamples)

    if (
        config.min_samples_leaf * 2 > nsamples ||
        config.min_samples_split > nsamples ||
        config.max_depth ≤ node.depth ||
        impurity < nsamples * eps(T) ||
        isconstant(buffer.yf, nsamples)
    )
        nodes[id] = Node(prediction, node.depth, impurity)
        return 0
    end

    best_purity = typemin(T)
    best_feature = 0
    threshold_lo = threshold_hi = first(X) # zero(T)

    for feature in eachindex(node.features)
        gatherfeature!(buffer, X, node.region, feature)
        q_bi_sort!(buffer.Xf, buffer.idxs, 1, nsamples, node.region.start - 1)

        @inbounds for (i, r) in enumerate(node.region)
            buffer.yf[i] = y[buffer.idxs[r]]
        end

        rsum = tsum
        lsum = zero(T)
        hi = 0
        last_f = first(buffer.Xf)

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

            if nl ≥ config.min_samples_leaf && nr ≥ config.min_samples_leaf
                purity = splitscore(L, lsum, rsum, nl, nr, tsum, nsamples)

                if purity > best_purity + eps(T)
                    threshold_lo = last_f
                    threshold_hi = curr_f
                    best_purity = purity
                    best_feature = feature
                end
            end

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

    @inbounds if (best_purity < config.min_purity_increase * nsamples)
        nodes[id] = Node(prediction, node.depth, impurity)
        return 0
    else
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
# checked exactly rather than through `impurity`, because `tssq - tsum²/n` carries
# a rounding error that grows with the targets' magnitude (three samples of 21.9
# give 2.3e-13, not 0), so no fixed tolerance can tell a pure node apart.
@inline function isconstant(yf::Vector{T}, n::Int) where {T<:AbstractFloat}
    y1 = yf[1]
    @inbounds for i in 2:n
        yf[i] == y1 || return false
    end
    return true
end

function summarize!(
    buffer::RegressionBuffer{L,T},
    node::BufferNode,
    y::Vector{T},
    nsamples::Int
) where {L<:RegressionLoss,T<:AbstractFloat}
    @inbounds for (i, r) in enumerate(node.region)
        buffer.yf[i] = y[buffer.idxs[r]]
    end

    tsum = zero(T)
    tssq = zero(T)
    @inbounds for i in 1:nsamples
        tsum += buffer.yf[i]
        tssq += riskterm(L, buffer, i)
    end

    return tsum, tssq
end
