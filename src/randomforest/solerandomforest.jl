# ---------------------------------------------------------------------------- #
#                      random forest classification fit                        #
# ---------------------------------------------------------------------------- #
function fit(
    config::RandomForestConfig{L,R,T},
    X::Matrix{T},
    y::Vector{R};
    w::Vector{T}=defaultweigths(T, y),
    classnames::Vector{String},
    vnames::Vector{String}=defaultnames(size(X, 2)),

    ntrees::Integer=100,
    sampling::Sampling=Subsample(),
    fraction::Real=0.7,
    subfeatures::Union{Nothing,Real}=nothing,
    oob::Bool=true,
    w=nothing,
    balanced::Bool=true,
    rng::AbstractRNG=Random.default_rng(),
    nthreads::Integer=Threads.nthreads(),
    check::Bool=true
) where {L<:ClassificationLoss,R<:Unsigned,T<:AbstractFloat}
    nobs, nfeats = check_data(X, y, vnames; check_values=check)
    ncls = length(classnames)
    isbinaryonly(config.loss) && ncls != 2 && throw(ArgumentError(
        "$L is defined for two-class problems only; got $ncls classes."))

    weights = prepareweights(T, w, y, ncls, nobs, balanced)
    cfg = forestconfig(config, M, nfeats, subfeatures)
    rule = initrule(cfg.loss, y, weights)
    members, oobidx = growforest(
        cfg, rule, X, y, weights, NoExposure{T}(), nobs, nfeats, ncls,
        ntrees, sampling, fraction, oob, rng, nthreads)

    return TreeEnsemble{M,R,T,typeof(make_tree_graph(R, T)),WeightedVote}(
        members, fill(one(T), length(members)),
        GraphConfig(vnames, classnames), oobidx)
end

# ---------------------------------------------------------------------------- #
#                        random forest regression fit                          #
# ---------------------------------------------------------------------------- #
function fit(
    config::RandomForestConfig{L,R,T},
    X::AbstractMatrix{T},
    y::Vector{T};
    ntrees::Integer=100,
    sampling::Sampling=Subsample(),
    fraction::Real=0.7,
    subfeatures::Union{Nothing,Real}=nothing,
    oob::Bool=true,
    w=nothing,
    exposure=nothing,
    vnames::Vector{String}=defaultnames(size(X, 2)),
    rng::AbstractRNG=Random.default_rng(),
    nthreads::Integer=Threads.nthreads(),
    check::Bool=true
) where {L<:RegressionLoss,R<:Unsigned,T<:AbstractFloat}
    nobs, nfeats = check_data(X, y, vnames; check_values=check)
    weights = prepareweights(T, w, nobs)

    expo = if exposure === nothing
        NoExposure{T}()
    else
        needsexposure(config.loss) || @warn "$L ignores the `exposure` argument."
        length(exposure) == nobs || throw(DimensionMismatch(
            "exposure has $(length(exposure)) elements but X has $nobs rows."))
        convert(Vector{T}, exposure)
    end

    cfg = forestconfig(config, M, nfeats, subfeatures)
    rule = initrule(cfg.loss, y, weights)
    expo = prepareexposure(rule, y, expo, weights)
    members, oobidx = growforest(
        cfg, rule, X, y, weights, expo, nobs, nfeats, 0,
        ntrees, sampling, fraction, oob, rng, nthreads)

    return TreeEnsemble{M,R,T,typeof(make_tree_graph(R, T)),WeightedMean}(
        members, fill(one(T), length(members)),
        GraphConfig(vnames), oobidx)
end