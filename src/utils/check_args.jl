# ---------------------------------------------------------------------------------------- #
#                                    input preparation                                     #
# ---------------------------------------------------------------------------------------- #
# the entropy orders are validated here, like the Tweedie power below. q = 1,
# where both formulas are singular, is kept: `noderisk` returns its limit, the
# Shannon entropy. the bound is checked after the conversion to T, so an order
# that T rounds to zero or to infinity is rejected too.
@inline check_loss(::Type{Tsallis}, ::Type{T}) where T = Tsallis(T(2.5))

# the Tsallis entropy is concave, hence a proper impurity, exactly for q > 0
function check_loss(::Type{Tsallis{Q}}, ::Type{T}) where {Q,T}
    (Q isa Real && isfinite(T(Q))) ||
        throw(ArgumentError("Tsallis order must be a finite real number, got Q = $Q."))
    q = T(Q)
    q > zero(T) || throw(ArgumentError(
        "Tsallis order must be positive, got Q = $Q: the Tsallis entropy is " *
        "a concave impurity only for Q > 0."
    ))
    return Tsallis{q}
end

@inline check_loss(::Type{Renyi}, ::Type{T}) where T = Renyi(T(2.5))

# the Rényi entropy is defined for q ≥ 0; q = 0 is the Hartley entropy, the log
# of the number of classes present, which `noderisk` computes as it stands
# since it only sums over non-empty classes
function check_loss(::Type{Renyi{Q}}, ::Type{T}) where {Q,T}
    (Q isa Real && isfinite(T(Q))) ||
        throw(ArgumentError("Renyi order must be a finite real number, got Q = $Q."))
    q = T(Q)
    q ≥ zero(T) || throw(ArgumentError(
        "Renyi order must be non-negative, got Q = $Q: the Rényi entropy is " *
        "defined only for Q ≥ 0."
    ))
    return Renyi{q}
end

# the Tweedie power is validated here, the earliest point where it is known.
# the boundary powers are delegated to the dedicated losses, which are the
# exact limits of the family and avoid the singular constant of the general
# formula: P = 0 is least squares, P = 1 Poisson and P = 2 Gamma.
@inline check_loss(::Type{Tweedie}, ::Type{T}) where T = Tweedie(T(1.5))

function check_loss(::Type{Tweedie{P}}, ::Type{T}) where {P,T}
    (P isa Real && isfinite(P)) ||
        throw(ArgumentError("Tweedie power must be a finite real number, got P = $P."))
    p = T(P)
    p === zero(T) && return Anova
    p === one(T) && return Poisson
    p === T(2) && return Gamma
    p < one(T) && throw(ArgumentError(
        "Tweedie power must be 0 or at least 1, got P = $P: no Tweedie " *
        "distribution exists for 0 < P < 1, and P < 0 is not supported."
    ))
    return Tweedie{p}
end

@inline check_loss(loss::Type{L}, ::Type{T}) where {L<:AbstractLoss,T} = loss

# the task fixes which losses make sense: the split search, the buffers and the
# leaf predictions are chosen from the loss's supertype, so a regression loss
# given with `Classifier` would silently grow a regression tree, and vice versa.
@inline check_task(::Type{Classifier}, ::Type{<:ClassificationLoss}) = nothing
@inline check_task(::Type{Regressor}, ::Type{<:RegressionLoss}) = nothing

function check_task(::Type{M}, ::Type{L}) where {M,L}
    expected = M <: Classifier ? "a ClassificationLoss" :
        M <: Regressor ? "a RegressionLoss" : "a loss matching the task"
    kind = L <: ClassificationLoss ? "classification loss" :
        L <: RegressionLoss ? "regression loss" : "loss"
    throw(ArgumentError("$M needs $expected, got the $kind $L."))
end

# map categorical labels onto integers
# sort classlabels
function assign(y::AbstractVector{S}) where {S}
    classlabels = sort!(unique(y))
    dict = Dict{S,Int}(v => i for (i, v) in enumerate(classlabels))
    return string.(classlabels), [dict[t] for t in y]
end

# compute class-balancing weights for the encoded labels `y`, which must take
# values in `1:nclasses`: `w[c]` is the weight of class `c`, chosen so that every
# class carries the same total weight `n / nclasses`.
function balance_weights(::Type{T}, y::Vector{Int}) where {T<:AbstractFloat}
    counts = zeros(Int, maximum(y))
    @inbounds for c in y
        counts[c] += 1
    end
    nclasses = count(>(0), counts)
    target = T(length(y) / nclasses)

    return [target / k for k in counts]
end

function balance_weights(::Type{T}, y::AbstractVector{S}) where {S,T<:AbstractFloat}
    _, y_coded = assign(y)
    return balance_weights(T, y_coded)
end

# choose the right data structure depending on loss function abstract supertype
# TODO add output eltype(X) for catching Modal
# TODO add methods for evotrees and Perrotta's solvers 
# buffertype(::Type{<:ClassificationLoss}) = ClassificationBuffer
# buffertype(::Type{<:RegressionLoss}) = RegressionBuffer
# TODO could be interesting, but since input parameters are different,
# and we expect do be hard as we put other models,
# we stick with specialized fits, that call its own buffer method for now.

function check_data(
    ::Type{L},
    X::Matrix{T},
    y::Vector{Int},
    vnames::Vector{String},
    classlabels::Vector{String}
) where {L<:ClassificationLoss,T<:AbstractFloat}
    nobs, nfeats = size(X)
    nclasses = length(classlabels)

    @assert length(y) == nobs "X and y dimension mismatch."
    @assert length(vnames) == nfeats "X and vnames dimension mismatch."
    check_missing(X, y)

    (L === DKM || L === Hellinger) &&
        @assert nclasses == 2 "$L is defined for two-class problems only."
    return nobs, nfeats
end

function check_data(
    ::Type{L},
    X::Matrix{T},
    y::Vector{T},
    vnames::Vector{String}
) where {L<:RegressionLoss,T<:AbstractFloat}
    nobs, nfeats = size(X)
    @assert length(y) == nobs "X and y dimension mismatch."
    @assert length(vnames) == nfeats "X and vnames dimension mismatch."

    L === Gamma && @assert all(y .> 0) "Gamma requires strictly positive targets."
    L === Poisson && @assert all(y .≥ 0) "Poisson requires non-negative targets."
    if L <: Tweedie
        if tweedie_power(L) > 2
            @assert all(y .> 0) "Tweedie with P > 2 requires strictly positive targets."
        else
            @assert all(y .≥ 0) "Tweedie requires non-negative targets."
        end
    end

    check_missing(X, y)

    return nobs, nfeats
end

function check_missing(X::Matrix{T}, y::Vector{<:Union{Int,T}}) where {T<:AbstractFloat}
    isinvalid(v) =
        ismissing(v) || isnothing(v) || (v isa AbstractFloat && isnan(v))

    any(isinvalid, X) &&
        throw(ArgumentError("X contains missing, nothing or NaN values."))
    any(isinvalid, y) &&
        throw(ArgumentError("y contains missing, nothing or NaN values."))
    return nothing
end

@inline defaultnames(n::Int) = ["V$i" for i in 1:n]
