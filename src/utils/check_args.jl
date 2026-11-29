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