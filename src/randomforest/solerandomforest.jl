# ---------------------------------------------------------------------------------------- #
#                                 SoleRandomForest struct                                  #
# ---------------------------------------------------------------------------------------- #
struct SoleRandomForest{L<:AbstractLoss,T<:AbstractFloat} <: AbstractSoleModel
    setup::RandomForestSetup{L,T}
    forest::Vector{DecisionGraph{L,T}}

    @inline SoleRandomForest(
        setup::RandomForestSetup{L,T},
        forest::Vector{DecisionGraph{L,T}}  
    ) where {L<:AbstractLoss,T<:AbstractFloat} = new{L,T}(setup, forest)
end

function SoleRandomForest(
    setup::RandomForestSetup{L,T},
    X::Matrix{T},
    y::Vector{Int},
    w::Vector{T},
    vnames::Vector{String},
    classlabels::Vector{String}
) where {L<:ClassificationLoss,T<:AbstractFloat}
    nobs = length(y)
    nsamples = floor(Int, setup.frac_samples * nobs)

    forest = Vector{DecisionGraph{L,T}}(undef, setup.ntrees)

    nb = BLAS.get_num_threads()
    BLAS.set_num_threads(1) # one BLAS thread per Julia thread
    Threads.@threads for i in eachindex(forest)
        # select samples to feed the tree, according to 'frac_samples'
        # if 'frac_samples' == 1.0 all the samples will be used
        idxs = setup.frac_samples === 1.0 ?
            (1:nobs) : sample(setup.dtsetup.rng, 1:nobs, nsamples; replace=false)

        # if balance_weigth is SubSamples a new weigth is calculated for every tree
        w_tree = setup.dtsetup.balance_weights === SubSamples ?
            balance_weights(T, view(y, idxs)) : w

        forest[i] = _SoleDecisionTree(
            setup.dtsetup,
            view(X, idxs, :),
            view(y, idxs),
            w_tree,
            vnames,
            classlabels
        )
    end
    BLAS.set_num_threads(nb) # restore

    return SoleRandomForest(setup, forest)
end

function SoleRandomForest(
    setup::RandomForestSetup{L,T},
    X::Matrix{T},
    y::Vector{T},
    vnames::Vector{String}
) where {L<:RegressionLoss,T<:AbstractFloat}
    nobs = length(y)
    nsamples = floor(Int, setup.fraction * nobs)
    rng = Random.Xoshiro(setup.seed)

    forest = Vector{DecisionGraph{L,T}}(undef, setup.ntrees)

    nb = BLAS.get_num_threads()
    BLAS.set_num_threads(1) # one BLAS thread per Julia thread
    Threads.@threads for i in eachindex(forest)
        idxs = rand(rng, 1:nobs, nsamples)
        forest[i] = _SoleDecisionTree(
            setup.dtsetup,
            view(X, idxs, :),
            view(y, idxs),
            vnames
        )
    end
    BLAS.set_num_threads(nb) # restore

    return SoleRandomForest(setup, forest)
end

# ---------------------------------------------------------------------------------------- #
#                                         methods                                          #
# ---------------------------------------------------------------------------------------- #
@inline SoleRandomForest(
    setup::RandomForestSetup{L,T},
    X::Matrix{T},
    y::Vector{Int};
    w::Vector{T}=balance_weights(setup.dtsetup.balance_weights, T, y),
    vnames::Vector{String}=defaultnames(size(X, 2)),
    classlabels::Vector{String}=string.(sort!(unique(y)))
) where {L<:ClassificationLoss,T<:AbstractFloat} =
    SoleRandomForest(setup, X, y, w, vnames, classlabels)

@inline SoleRandomForest(
    setup::RandomForestSetup{L,T},
    X::Matrix{T},
    y::Vector{T};
    vnames::Vector{String}=defaultnames(size(X, 2))
) where {L<:RegressionLoss,T<:AbstractFloat} =
    SoleRandomForest(setup, X, y, vnames)

@inline SoleRandomForest(
    setup::RandomForestSetup{L,T},
    X::Matrix{<:AbstractFloat},
    y::Vector{Int};
    kwargs...
) where {L<:ClassificationLoss,T<:AbstractFloat} =
    SoleRandomForest(setup, T.(X), y; kwargs...)

@inline SoleRandomForest(
    setup::RandomForestSetup{L,T},
    X::Matrix{<:AbstractFloat},
    y::Vector{<:AbstractFloat};
    kwargs...
) where {L<:RegressionLoss,T<:AbstractFloat} =
    SoleRandomForest(setup, T.(X), T.(y); kwargs...)

function SoleRandomForest(
    setup::RandomForestSetup{L,T},
    X::AbstractMatrix,
    y::AbstractVector;
    vnames::Vector{String}=defaultnames(size(X, 2)),
) where {L<:ClassificationLoss,T<:AbstractFloat}
    classlabels, y_coded = assign(y)
    w = balance_weights(setup.dtsetup.balance_weights, T, y_coded)
    SoleRandomForest(
        setup,
        X isa Matrix{T} ? X : Matrix{T}(X),
        y_coded,
        w,
        vnames,
        classlabels
    )
end

function SoleRandomForest(
    setup::RandomForestSetup{L,T},
    Xdf::AbstractDataFrame,
    y::AbstractVector;
    vnames=names(Xdf)
) where {L<:ClassificationLoss,T<:AbstractFloat}
    classlabels, y_coded = assign(y)
    w = balance_weights(setup.dtsetup.balance_weights, T, y_coded)
    SoleRandomForest(setup, Matrix{T}(Xdf), y_coded, w, vnames, classlabels)
end

@inline SoleRandomForest(
    setup::RandomForestSetup{L,T},
    X::AbstractMatrix,
    y::AbstractVector;
    vnames::Vector{String}=defaultnames(size(X, 2)),
) where {L<:RegressionLoss,T<:AbstractFloat} =
    SoleRandomForest(setup, X isa Matrix{T} ? X : Matrix{T}(X), Vector{T}(y), vnames)

@inline SoleRandomForest(
    setup::RandomForestSetup{L,T},
    Xdf::AbstractDataFrame,
    y::AbstractVector;
    vnames=names(Xdf)
) where {L<:RegressionLoss,T<:AbstractFloat} =
    SoleRandomForest(setup, Matrix{T}(Xdf), Vector{T}(y), vnames)

function SoleRandomForest(
    ::Type{M},
    args...;
    loss::Type{L}=M === Classifier ? Entropy : Anova,
    kwargs...
) where {M<:AbstractMethod,L<:AbstractLoss}
    check_task(M, loss)
    # split the keywords between the fit (`vnames`, `w`) and the setup (all others)
    kw = values(kwargs)
    setup_kw = Base.structdiff(kw, NamedTuple{(:vnames, :w)})
    fit_kw = Base.structdiff(kw, setup_kw)
    setup = RandomForestSetup{L}(; setup_kw...)
    return SoleRandomForest(setup, args...; fit_kw...)
end