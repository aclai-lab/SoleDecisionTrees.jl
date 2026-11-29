# ---------------------------------------------------------------------------------------- #
#                                        utils                                             #
# ---------------------------------------------------------------------------------------- #
@inline tweedie_c(p::T) where {T} = one(T) / (T(2) - p) - one(T) / (one(T) - p)

@inline tweedie_power(::Type{Tweedie{P}}) where {P} = P

# ---------------------------------------------------------------------------------------- #
#                                  target normalisation                                    #
# ---------------------------------------------------------------------------------------- #
# the criteria below see the node's targets as z = (y - shift) / scale, with
# shift = targetshift(L, m) and scale = targetscale(L, m) for the node mean m,
# and every sufficient statistic is a sum over z: tsum = Σz and
# tssq = Σ riskterm(L, z).
#
# the targets are centred because the scores are differences of sums that are
# large next to their difference when the mean is large relative to the spread:
# Σy² - (Σy)²/n of raw targets in Float32 with a mean of 1e6 and a spread of 0.5
# is exactly 0, and the deviances cancel the same way in Σlog y and in the
# n·log(ȳ) terms of the split score. on z every sum stays as small as the
# spread itself, and the deviance scores are written with log1p and expm1 so
# that the terms linear in z, which cancel in exact arithmetic, are never formed.
#
# least squares is shift-invariant, so its targets are only centred (scale 1).
# the deviances are not, but they scale: D(c·y; c·μ) = c^(2-p) D(y; μ) for the
# variance power p (1 Poisson, 2 gamma). so their targets are also divided by
# the mean, which turns y into 1 + z and gives the deviance in units of the node
# mean; `riskscale` converts back. any other regression loss sees its raw
# targets (shift 0, scale 1).
const DevianceLoss = Union{Type{Gamma},Type{Poisson},Type{<:Tweedie}}

@inline targetshift(::Type{<:RegressionLoss}, ::T) where {T<:AbstractFloat} = zero(T)

@inline targetshift(
    ::Union{Type{Anova},Type{FriedmanMSE},DevianceLoss},
    m::T
) where {T<:AbstractFloat} = m

@inline targetscale(::Type{<:RegressionLoss}, ::T) where {T<:AbstractFloat} = one(T)

# a node whose targets are all zero (allowed for Poisson and Tweedie with
# 1 < P < 2) has m = 0: it is constant and becomes a leaf, and scaling by one
# keeps its z, and with it every sum, at zero.
@inline targetscale(::DevianceLoss, m::T) where {T<:AbstractFloat} =
    m > zero(T) ? m : one(T)

# factor that turns a risk computed on z into the risk of the targets: s^(2-p)
# by the scaling law above, one whenever the scale is.
@inline riskscale(::Type{<:RegressionLoss}, ::T) where {T<:AbstractFloat} = one(T)

@inline riskscale(::Type{Poisson}, s::T) where {T<:AbstractFloat} = s

@inline riskscale(::Type{Tweedie{P}}, s::T) where {P,T<:AbstractFloat} = s^(T(2) - P)

# smallest per-sample risk, on the scale of z, that the computation resolves: a
# node whose risk is below n times this is treated as pure. by default this is
# the absolute eps(T) the package has always used (for least squares the risk
# is then in squared target units). for the deviances it is eps(T)²: on z a
# node's deviance is about Σz², computed with an error of about eps(T)·Σ|z|, so
# it carries information until the spread of z falls to eps(T).
@inline riskfloor(::Type{<:RegressionLoss}, ::Type{T}) where {T<:AbstractFloat} = eps(T)

@inline riskfloor(::DevianceLoss, ::Type{T}) where {T<:AbstractFloat} = eps(T)^2

# margin by which a candidate split must beat the best one so far, given the
# node's Σ|z|, so that candidates whose scores differ only by rounding (such as
# the same partition reached through two features) go to the earliest. by
# default the absolute eps(T) the package has always used. the deviance scores
# on z are made of terms about as large as the sides' sums of z, so their
# rounding error, and their margin, is eps(T)·Σ|z|: an absolute eps(T) would
# swamp the gains of a target with a small relative spread, whose deviance is
# scale-free and can be far below one.
@inline splittol(::Type{<:RegressionLoss}, ::T) where {T<:AbstractFloat} = eps(T)

@inline splittol(::DevianceLoss, tabs::T) where {T<:AbstractFloat} = eps(T) * tabs

# (1 + z)^e - 1 without rounding (1 + z) first. -1 at z = -1 for e > 0.
@inline powm1(z::T, e::T) where {T<:AbstractFloat} = expm1(e * log1p(z))

# ---------------------------------------------------------------------------------------- #
#                                     node impurity                                        #
# ---------------------------------------------------------------------------------------- #
# deviance of a node on the scale of z (see `targetshift`), from tsum = Σz and
# tssq = Σ riskterm(L, z), clamped at zero.
function noderisk(
    ::Union{Type{Anova},Type{FriedmanMSE}},
    tsum::T,
    tssq::T,
    nsamples::Int
) where {T<:AbstractFloat}
    nsamples ≤ 0 && return zero(T)
    return max(zero(T), tssq - tsum * tsum / nsamples)
end

# 2 Σ -log(y/μ) with y = 1 + z and μ = 1 + z̄: 2 (n log1p(z̄) - Σ log1p(z))
function noderisk(
    ::Type{Gamma},
    tsum::T,
    tssq::T,
    nsamples::Int
) where {T<:AbstractFloat}
    (nsamples ≤ 0 || nsamples + tsum ≤ zero(T)) && return zero(T)
    return max(zero(T), T(2) * (nsamples * log1p(tsum / nsamples) - tssq))
end

# with y^e = 1 + powm1(z, e) the constant terms cancel, since
# 1/((1-P)e) + c_P = 0, leaving 2 (Σ powm1(z) / ((1-P)e) + c_P n powm1(z̄))
function noderisk(
    ::Type{Tweedie{P}},
    tsum::T,
    tssq::T,
    nsamples::Int,
) where {P,T<:AbstractFloat}
    (nsamples ≤ 0 || nsamples + tsum ≤ zero(T)) && return zero(T)
    e = T(2) - P
    dev = T(2) * (tssq / ((one(T) - P) * e) +
        tweedie_c(P) * nsamples * powm1(tsum / nsamples, e))
    return max(zero(T), dev)
end

# Poisson deviance about the node mean, 2 Σ [y log(y/μ) - (y - μ)] =
# 2 (Σ y log y - S log μ) since Σ (y - μ) = 0. with y = 1 + z, μ = 1 + z̄ and
# S = n + Σz this is 2 (Σ (1 + z) log1p(z) - S log1p(z̄)), the log of the mean
# cancelling. a node whose targets are all zero has zero deviance.
function noderisk(
    ::Type{Poisson},
    tsum::T,
    tssq::T,
    nsamples::Int
) where {T<:AbstractFloat}
    (nsamples ≤ 0 || nsamples + tsum ≤ zero(T)) && return zero(T)
    return max(zero(T), T(2) * (tssq - (nsamples + tsum) * log1p(tsum / nsamples)))
end

# ---------------------------------------------------------------------------------------- #
#                                       risk terms                                         #
# ---------------------------------------------------------------------------------------- #
# per-sample term a(z) of the node deviance, summed into `tssq`. z = -1 is a
# zero target, allowed for Poisson and for Tweedie with 1 < P < 2.
@inline riskterm(::Union{Type{Anova},Type{FriedmanMSE}}, z::T) where {T<:AbstractFloat} =
    z * z

@inline riskterm(::Type{Gamma}, z::T) where {T<:AbstractFloat} =
    z > -one(T) ? log1p(z) : zero(T)

@inline riskterm(::Type{Tweedie{P}}, z::T) where {P,T<:AbstractFloat} =
    powm1(z, T(2) - P)

@inline riskterm(::Type{Poisson}, z::T) where {T<:AbstractFloat} =
    z > -one(T) ? (one(T) + z) * log1p(z) : zero(T)
# ---------------------------------------------------------------------------------------- #
#                                       node score                                         #
# ---------------------------------------------------------------------------------------- #
@inline nodescore(
    ::Type{Anova},
    tsum::T,
    nsamples::Int
) where {T<:AbstractFloat} =
    nsamples > zero(T) ? tsum * tsum / nsamples : zero(T)

@inline nodescore(
    ::Type{FriedmanMSE},
    ::T,
    ::Int
) where {T<:AbstractFloat} = zero(T)

# the deviance scores below are on the scale of z, and drop every term that is
# linear in the count n or in the target sum n + Σz: the children's counts and
# sums add up to the parent's, so such terms cancel in a split score. a side
# whose mean is not positive (n + Σz ≤ 0, an all-zero side up to rounding) is
# scored as μ = 0.
@inline function nodescore(
    ::Type{Gamma},
    tsum::T,
    nsamples::Int
) where {T<:AbstractFloat}
    (nsamples ≤ 0 || nsamples + tsum ≤ zero(T)) && return zero(T)
    return -T(2) * nsamples * log1p(tsum / nsamples)
end

# -2 c_P n μ^(2-P), without its constant part -2 c_P n. μ = 0 contributes
# 2 c_P n, the limit μ^(2-P) → 0 for P < 2.
@inline function nodescore(
    ::Type{Tweedie{P}},
    tsum::T,
    nsamples::Int
) where {P,T<:AbstractFloat}
    nsamples ≤ 0 && return zero(T)
    z̄ = max(tsum / nsamples, -one(T))
    return -T(2) * tweedie_c(P) * nsamples * powm1(z̄, T(2) - P)
end

# `2 S log μ`, taken as zero when S = 0 (the limit of x log x)
@inline function nodescore(
    ::Type{Poisson},
    tsum::T,
    nsamples::Int
) where {T<:AbstractFloat}
    (nsamples ≤ 0 || nsamples + tsum ≤ zero(T)) && return zero(T)
    return T(2) * (nsamples + tsum) * log1p(tsum / nsamples)
end

# ---------------------------------------------------------------------------------------- #
#                                       split score                                        #
# ---------------------------------------------------------------------------------------- #
function splitscore(
    L::Type{Anova},
    lsum::T,
    rsum::T,
    nl::Int,
    nr::Int,
    tsum::T,
    nsamples::Int
) where {T<:AbstractFloat}
    (nl ≤ 0 || nr ≤ 0) && return typemin(T)
    score = lsum * lsum / nl + rsum * rsum / nr
    return score - nodescore(L, tsum, nsamples)
end

function splitscore(
    L::Type{FriedmanMSE},
    lsum::T,
    rsum::T,
    nl::Int,
    nr::Int,
    tsum::T,
    nsamples::Int
) where {T<:AbstractFloat}
    (nl ≤ 0 || nr ≤ 0) && return typemin(T)
    d = lsum / nl - rsum / nr
    score = nl * nr * d * d / (nl + nr)
    return score - nodescore(L, tsum, nsamples)
end

function splitscore(
    L::Type{Gamma},
    lsum::T,
    rsum::T,
    nl::Int,
    nr::Int,
    tsum::T,
    nsamples::Int
) where {T<:AbstractFloat}
    (nl ≤ 0 || nr ≤ 0) && return typemin(T)
    (nl + lsum ≤ zero(T) || nr + rsum ≤ zero(T)) && return typemin(T)
    score = nodescore(L, lsum, nl) + nodescore(L, rsum, nr)
    return score - nodescore(L, tsum, nsamples)
end

# for 1 < P < 2 an all-zero child has zero deviance (μ^(2-P) → 0 as μ → 0), and
# `nodescore` scores it as μ = 0; a running sum that rounding left slightly
# below an all-zero side is treated the same way. for P > 2 the
# deviance of a zero-mean child diverges, so such a split is rejected; this
# cannot happen on valid data, since `check_data` requires y > 0 there.
function splitscore(
    L::Type{Tweedie{P}},
    lsum::T,
    rsum::T,
    nl::Int,
    nr::Int,
    tsum::T,
    nsamples::Int
) where {P,T<:AbstractFloat}
    (nl ≤ 0 || nr ≤ 0) && return typemin(T)
    P > 2 && (nl + lsum ≤ zero(T) || nr + rsum ≤ zero(T)) && return typemin(T)
    score = nodescore(L, lsum, nl) + nodescore(L, rsum, nr)
    return score - nodescore(L, tsum, nsamples)
end

# an all-zero child has zero deviance, so it contributes nothing: `nodescore`
# returns zero for it, and a running sum that rounding left slightly negative
# is treated the same way.
function splitscore(
    L::Type{Poisson},
    lsum::T,
    rsum::T,
    nl::Int,
    nr::Int,
    tsum::T,
    nsamples::Int
) where {T<:AbstractFloat}
    (nl ≤ 0 || nr ≤ 0) && return typemin(T)
    score = nodescore(L, lsum, nl) + nodescore(L, rsum, nr)
    return score - nodescore(L, tsum, nsamples)
end
