# ---------------------------------------------------------------------------- #
#                                   utils                                      #
# ---------------------------------------------------------------------------- #
@inline function partition!(
    Xf::Vector{T},
    idxs::Vector{R},
    pivot::T,
    region::UnitRange{R}
) where {R<:Unsigned,T<:Float}
    i, j = zero(R), R(length(region)) + one(R)
    r = first(region) - one(R)

    @inbounds while true
        i += one(R)
        while Xf[i] ≤ pivot
            i += one(U)
        end

        j -= one(U)
        while Xf[j] > pivot
            j -= one(U)
        end

        # i ≥ j && @show j
        i ≥ j && return j

        Xf[i], Xf[j] = Xf[j], Xf[i]
        idxs[r+i], idxs[r+j] = idxs[r+j], idxs[r+i]
    end
end

# ---------------------------------------------------------------------------- #
#                               split decision                                 #
# ---------------------------------------------------------------------------- #
function split!(
    nodes::MetaGraph,
    node::BufferNode{R,T},
    config::DecisionTreeClassifier{R,L},
    X::Matrix{T},
    y_coded::Vector{R},
    w::Vector{T},
    buffer::BufferState,
    idxs::Vector{R}
) where {R<:Unsigned,L<:LossFunction,T<:Float}
    nsamples = length(node.region)

    fill!(buffer.nc, zero(T))
    @inbounds for i in node.region
        buffer.nc[y_coded[idxs[i]]] += w[idxs[i]]
    end

    # total weighted sample count
    nt = T(sum(buffer.nc))
    label = argmax(buffer.nc)

    # calculate node impurity
    node.impurity = nt * L()(buffer.nc, nt)

    # leaf conditions
    if (
        config.min_samples_leaf * 2 > nsamples ||
        config.min_samples_split > nsamples ||
        config.max_depth ≤ node.depth ||
        buffer.nc[label] == nt
    )
        nodes[node.node_id] =
            Leaf{R}(buffer.classnames[label], node.depth, node.impurity)

        return false
    end

    r_start = node.region.start - 1
    features = node.features
    n_features = length(features)
    best_purity = typemin(T)
    best_feature = zero(R)
    threshold_lo = X[1]
    threshold_hi = X[1]

    # index of the first feature to analyze
    fixed_idx = 1
    # the number of new constants found during this split
    n_const = 0
    # true if every feature is constant
    unsplittable = true
    # the number of non constant features we will see if
    # only sample n_features used features
    # is a hypergeometric random variable
    total_features = size(X, 2)
    # this is the total number of features that we expect to not
    # be one of the known constant features. since we know exactly
    # what the non constant features are, we can sample at 'non_consts_used'
    # non constant features instead of going through every feature randomly.
    non_consts_used = hypergeometric(
        n_features,
        total_features - n_features,
        config.n_subfeatures,
        rng
    )

    @inbounds while (unsplittable ||
            fixed_idx ≤ non_consts_used) && fixed_idx ≤ n_features
        # for decisiontree compatibility, rng could be deprecated in near future
        feature = config.use_feat_rnd ? let
            rnd_idx = rand(rng, fixed_idx:n_features)
            features[fixed_idx], features[rnd_idx] =
                features[rnd_idx], features[fixed_idx]
            features[fixed_idx]
        end : features[fixed_idx]

        fill!(buffer.ncl, zero(T))
        buffer.ncr[:] = buffer.nc
        @inbounds for i in 1:nsamples
            buffer.Xf[i] = X[idxs[i + r_start], feature]
        end

        q_bi_sort!(buffer.Xf, idxs, 1, nsamples, r_start)

        @inbounds for i in 1:nsamples
            buffer.yf[i] = y_coded[idxs[i + r_start]]
            buffer.wf[i] = w[idxs[i + r_start]]
        end

        hi = 0
        nl, nr = zero(T), nt
        is_constant = true
        last_f = buffer.Xf[1]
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

            (lo != 1) && (is_constant = false)

            if lo - 1 ≥ config.min_samples_leaf &&
                    nsamples - (lo - 1) ≥ config.min_samples_leaf
                unsplittable = false
                purity = -(nl * L()(buffer.ncl, nl) + nr * L()(buffer.ncr, nr))
                if purity > best_purity && !isapprox(purity, best_purity)
                    threshold_lo = last_f
                    threshold_hi = curr_f
                    best_purity = purity
                    best_feature = feature
                end
            end

            if (hi << 1) < nsamples + lo
                @inbounds for i in lo:hi
                    buffer.ncr[buffer.yf[i]] -= buffer.wf[i]
                end
            else
                fill!(buffer.ncr, zero(T))
                @inbounds for i in (hi + 1):nsamples
                    buffer.ncr[buffer.yf[i]] += buffer.wf[i]
                end
            end

            nr = zero(T)
            @inbounds for lab in 1:length(buffer.classnames)
                nr += buffer.ncr[lab]
                buffer.ncl[lab] = buffer.nc[lab] - buffer.ncr[lab]
            end

            nl = nt - nr
            last_f = curr_f
        end

        if is_constant
            n_const += 1
            features[fixed_idx], features[n_const] =
                features[n_const], features[fixed_idx]
        end
        fixed_idx += 1
    end

    @inbounds if (
        unsplittable ||
            (best_purity + node.impurity <
                config.min_purity_increase * nt)
    )
        nodes[node.node_id] =
            Leaf{R}(buffer.classnames[label], node.depth, node.impurity)

        return false
    else
        @inbounds for i in 1:nsamples
            buffer.Xf[i] = X[idxs[i + r_start], best_feature]
        end

        threshold = (threshold_lo + threshold_hi) / 2.0

        node.split_at = partition!(buffer.Xf, idxs, threshold_lo, node.region)

        node.features = features[(n_const + 1):n_features]
        nodes[node.node_id] = Node{R}(
            best_feature,
            threshold,
            buffer.vnames[best_feature],
            node.depth,
            node.impurity
        )
    end

    return true
end
