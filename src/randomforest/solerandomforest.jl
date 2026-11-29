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
    vnames::Vector{String},
    classlabels::Vector{String}
) where {L<:ClassificationLoss,T<:AbstractFloat}
    nobs = length(y)
    nsamples = floor(Int, setup.fraction * nobs)
    rng = Random.Xoshiro(setup.seed)

    forest = Vector{DecisionGraph{L,T}}(undef, setup.ntrees)

    nb = BLAS.get_num_threads()
    BLAS.set_num_threads(1) # one BLAS thread per Julia thread
    Threads.@threads for i in eachindex(forest)
        idxs = rand(rng, 1:nobs, nsamples)
        w = setup.balance_weights ? balance_weights(T, y[idxs]) : ones(T, y[idxs])
        forest[i] = _SoleDecisionTree(
            setup.dtsetup,
            X[idxs,:],
            y[idxs],
            w,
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
            X[idxs,:],
            y[idxs],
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
    vnames::Vector{String}=defaultnames(size(X, 2)),
    classlabels::Vector{String}=string.(sort!(unique(y)))
) where {L<:ClassificationLoss,T<:AbstractFloat} =
    SoleRandomForest(setup, X, y, vnames, classlabels)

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
    SoleRandomForest(
        setup,
        X isa Matrix{T} ? X : Matrix{T}(X),
        y_coded,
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
    SoleRandomForest(setup, Matrix{T}(Xdf), y_coded, vnames, classlabels)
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
