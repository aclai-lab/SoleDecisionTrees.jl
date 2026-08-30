# ---------------------------------------------------------------------------- #
#                                   utils                                      #
# ---------------------------------------------------------------------------- #
@inline function partition!(
    Xf::Vector{T},
    idxs::Vector{R},
    pivot::T,
    region::UnitRange{R}
)::R where {R<:Unsigned,T<:AbstractFloat}
    i, j = zero(R), R(length(region)) + one(R)
    r = first(region) - one(R)

    @inbounds while true
        i += one(R)
        while Xf[i] ≤ pivot
            i += one(R)
        end

        j -= one(R)
        while Xf[j] > pivot
            j -= one(R)
        end

        i ≥ j && return j

        Xf[i], Xf[j] = Xf[j], Xf[i]
        idxs[r+i], idxs[r+j] = idxs[r+j], idxs[r+i]
    end
end

function summarize!(
    buffer::ClassificationBuffer{L,R,T},
    y::Vector{R},
    w::Vector{T}
) where {L<:ClassificationLoss,R<:Unsigned,T<:AbstractFloat}
    fill!(buffer.nc, zero(T))
    @inbounds for i in buffer.node.region
        idx = y[buffer.idxs[i]]
        buffer.nc[idx] += w[idx]
    end
    buffer.nsum = sum(buffer.nc)
end

# ---------------------------------------------------------------------------- #
#                          split decision classifier                           #
# ---------------------------------------------------------------------------- #
function split!(
    nodes::MetaGraph,
    config::DecisionTreeConfig{L,R,T},
    buffer::ClassificationBuffer{L,R,T},
    X::Matrix{T},
    y::Vector{R},
    w::Vector{T},
    vnames::Vector{String},
    classlabels::Vector{String}
) where {L<:ClassificationLoss,R<:Unsigned,T<:AbstractFloat}
    node = buffer.node
    nsamples = length(node.region)

    summarize!(buffer, y, w)
    prediction = argmax(buffer.nc)

    nt = buffer.nsum
    node.impurity = nt * L()(buffer.nc, nt, config.q)

    # leaf conditions
    if (
        config.min_samples_leaf * 2 > nsamples ||
        config.min_samples_split > nsamples ||
        config.max_depth ≤ node.depth ||
        buffer.nc[prediction] == nt
    )
        nodes[node.node_id] =
            Node(R(prediction), node.depth, node.impurity)

        return false
    end

    best_purity = typemin(T)
    best_gain = typemin(T)
    best_feature = zero(R)
    threshold_lo = threshold_hi = first(X)

    for feature in eachindex(node.features)
        fill!(buffer.ncl, zero(T))
        buffer.ncr[:] = buffer.nc
        @inbounds for (i,r) in enumerate(node.region)
            buffer.Xf[i] = X[buffer.idxs[r], feature]
        end

        q_bi_sort!(buffer.Xf, buffer.idxs, 1, nsamples, node.region.start - 1)

        @inbounds for (i,r) in enumerate(node.region)
            buffer.yf[i] = y[buffer.idxs[r]]
            # buffer.wf[i] = w[buffer.idxs[r]]
        end

        hi = zero(R)
        nl, nr = zero(T), nt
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

            if lo - 1 ≥ config.min_samples_leaf &&
                    nsamples - (lo - 1) ≥ config.min_samples_leaf
                purity = L()(buffer.ncl, buffer.ncr, nl, nr, config.q)
                if purity > best_purity + eps(T)
                    threshold_lo = last_f
                    threshold_hi = curr_f
                    best_purity = purity
                    best_gain = gain(
                        L(),
                        purity,
                        buffer.ncl,
                        buffer.ncr,
                        nl,
                        nr
                    )
                    best_feature = feature
                end
            end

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

    @inbounds if (
        best_gain + node.impurity < config.min_purity_increase * nt
    )
        nodes[node.node_id] =
            Node(R(prediction), node.depth, node.impurity)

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
            R(best_feature),
            threshold,
            node.depth,
            node.impurity
        )
    end

    return true
end

# ---------------------------------------------------------------------------- #
#                          split decision regressor                            #
# ---------------------------------------------------------------------------- #
function split!(
    nodes::MetaGraph,
    # node::BufferNode{R,T},
    config::DecisionTreeConfig{L,R,T},
    buffer::RegressionBuffer,
    X::Matrix{T},
    y::Vector{T},
    vnames::Vector{String}
) where {L<:RegressionLoss,R<:Unsigned,T<:AbstractFloat}
    node = buffer.node
    nsamples = length(node.region)

    @inbounds for (i, r) in enumerate(node.region)
        buffer.yf[i] = y[buffer.idxs[r]]
    end

    # running statistics: sum and sum of squares
    tsum = zero(T)
    tssq = zero(T)
    @inbounds @simd for i in 1:nsamples
        tsum += buffer.yf[i]
        tssq += buffer.yf[i] * buffer.yf[i]
    end

    prediction = tsum / nsamples                   # node prediction (mean)
    node.impurity = tssq - tsum * prediction       # SSE = Σy² - n·ȳ²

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
                # maximizing lsum²/nl + rsum²/nr ≡ minimizing left+right SSE
                purity = lsum * lsum / nl + rsum * rsum / nr
                if purity > best_purity + eps(T)
                    threshold_lo = last_f
                    threshold_hi = curr_f
                    best_purity = purity
                    best_feature = R(feature)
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

    @inbounds if (
        best_purity - tsum * prediction < config.min_purity_increase * nsamples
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
