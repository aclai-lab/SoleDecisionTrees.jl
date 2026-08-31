# ---------------------------------------------------------------------------- #
#                                   utils                                      #
# ---------------------------------------------------------------------------- #
function summarize!(
    buffer::RegressionBuffer{L,R,T},
    y::Vector{T},
    nsamples::Int
) where {L<:RegressionLoss,R<:Unsigned,T<:AbstractFloat}
    @inbounds for (i, r) in enumerate(buffer.node.region)
        buffer.yf[i] = y[buffer.idxs[r]]
    end
    # buffer.tsum = sum(view(buffer.yf, 1:nsamples))
    buffer.tsum = zero(T)
    buffer.tssq = zero(T)
    @inbounds for i in 1:nsamples
        buffer.tsum += buffer.yf[i]
        buffer.tssq += buffer.yf[i] * buffer.yf[i]
    end
end

# ---------------------------------------------------------------------------- #
#                          split decision regressor                            #
# ---------------------------------------------------------------------------- #
function split!(
    nodes::MetaGraph,
    config::DecisionTreeConfig{L,R,T},
    buffer::RegressionBuffer,
    X::Matrix{T},
    y::Vector{T}
) where {L<:RegressionLoss,R<:Unsigned,T<:AbstractFloat}
    node = buffer.node
    nsamples = length(node.region)
    summarize!(buffer, y, nsamples)

    # @show nsamples, buffer.tsum

    prediction = buffer.tsum / nsamples
    node.impurity = buffer.tssq - buffer.tsum * prediction

    # leaf conditions (impurity tolerance matches DecisionTreeConfig.jl)
    if (
        config.min_samples_leaf * 2 > nsamples ||
        config.min_samples_split > nsamples ||
        config.max_depth ≤ node.depth ||
        node.impurity < nsamples * eps(T)
    )
        nodes[node.node_id] = Node(prediction, node.depth, node.impurity)
        return false
    end

    best_purity = typemin(T)
    best_feature = zero(R)
    threshold_lo = threshold_hi = first(X)

    for feature in eachindex(node.features)
        @inbounds for (i, r) in enumerate(node.region)
            buffer.Xf[i] = X[buffer.idxs[r], feature]
        end

        q_bi_sort!(buffer.Xf, buffer.idxs, 1, nsamples, node.region.start - 1)

        @inbounds for (i, r) in enumerate(node.region)
            buffer.yf[i] = y[buffer.idxs[r]]
        end

        buffer.rsum = buffer.tsum
        buffer.lsum = zero(T)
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
                # maximizing lsum²/nl + rsum²/nr ≡ minimizing left+right SSE
                purity = buffer.lsum * buffer.lsum / nl + buffer.rsum * buffer.rsum / nr
                if purity > best_purity + eps(T)
                    threshold_lo = last_f
                    threshold_hi = curr_f
                    best_purity = purity
                    best_feature = R(feature)
                end
            end

            if (hi << 1) < nsamples + lo
                @inbounds @simd for i in lo:hi
                    buffer.rsum -= buffer.yf[i]
                end
            else
                buffer.rsum = zero(T)
                @inbounds @simd for i in (hi + 1):nsamples
                    buffer.rsum += buffer.yf[i]
                end
            end

            buffer.lsum = buffer.tsum - buffer.rsum
            last_f = curr_f
        end
    end

    @inbounds if (
        best_purity - buffer.tsum * prediction < config.min_purity_increase * nsamples
    )
        nodes[node.node_id] = Node(prediction, node.depth, node.impurity)
        return false
    else
        @inbounds for i in 1:nsamples
            buffer.Xf[i] =
                X[buffer.idxs[i + node.region.start - 1], best_feature]
        end

        threshold = (threshold_lo + threshold_hi) / T(2)

        node.split_at = partition!(
            buffer.Xf,
            buffer.idxs,
            threshold_lo,
            node.region
        )

        nodes[node.node_id] = Node(
            best_feature,
            threshold,
            node.depth,
            node.impurity
        )
    end

    return true
end
