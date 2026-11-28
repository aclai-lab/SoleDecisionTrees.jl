# ---------------------------------------------------------------------------------------- #
#                                        utils                                             #
# ---------------------------------------------------------------------------------------- #
@inline tweedie_c(p::T) where {T} = one(T) / (T(2) - p) - one(T) / (one(T) - p)

# ---------------------------------------------------------------------------------------- #
#                                     node impurity                                        #
# ---------------------------------------------------------------------------------------- #
function noderisk(
    ::Union{Type{Anova},Type{FriedmanMSE}},
    tsum::T,
    tssq::T,
    nsamples::Int
) where {T<:AbstractFloat}
    nsamples ≤ 0 && return zero(T)
    return max(zero(T), tssq - tsum * tsum / nsamples)
end

function noderisk(
    ::Type{Gamma},
    tsum::T,
    tssq::T,
    nsamples::Int
) where {T<:AbstractFloat}
    (nsamples ≤ 0 || tsum ≤ zero(T)) && return zero(T)
    return max(zero(T), T(2) * (nsamples * log(tsum / nsamples) - tssq))
end

function noderisk(
    ::Type{Tweedie{P}},
    tsum::T,
    tssq::T,
    nsamples::Int,
) where {P,T<:AbstractFloat}
    (nsamples ≤ 0 || tsum ≤ zero(T)) && return zero(T)
    e = T(2) - P
    μ = tsum / nsamples
    dev = T(2) * (tssq / ((one(T) - P) * e) + tweedie_c(P) * nsamples * μ^e)
    return max(zero(T), dev)
end

# function poisson(
#     tsum::T,
#     tssq::T,
#     nsamples::Int,
# s::Exposure{T}
# ) where {T<:AbstractFloat}
# #     (s.wt ≤ zero(T) || s.wd ≤ zero(T)) && return zero(T)
# #     return max(zero(T), T(2) * (racc - s.wd * log(s.wd / s.wt)))
# end

# ---------------------------------------------------------------------------------------- #
#                                       risk terms                                         #
# ---------------------------------------------------------------------------------------- #
function riskterm(
    ::Union{Type{Anova},Type{FriedmanMSE}},
    buffer::RegressionBuffer{L,T},
    i::Int
) where {L<:RegressionLoss,T}
    y = buffer.yf[i]
    return y * y
end

function riskterm(
    ::Type{Gamma},
    buffer::RegressionBuffer{L,T},
    i::Int
) where {L<:RegressionLoss,T<:AbstractFloat}
    y = buffer.yf[i]
    return y > zero(T) ? log(y) : zero(T)
end

function riskterm(
    ::Type{Tweedie{P}},
    buffer::RegressionBuffer{L,T},
    i::Int
) where {P,L<:RegressionLoss,T<:AbstractFloat}
    y = buffer.yf[i]
    e = oftype(y, 2) - oftype(y, P)
    return y > zero(T) ? y^e : zero(T)
end

# Base.@propagate_inbounds @inline function riskterm(::Poisson, ctx::NodeCtx, i::Integer)
#     @inbounds y = ctx.yf[i]
#     y ≤ zero(y) && return zero(y)
#     t = gete(ctx.ef, i)
#     return y * log(y / t)
# end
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

@inline function nodescore(
    ::Type{Gamma},
    tsum::T,
    nsamples::Int
) where {T<:AbstractFloat}
    (nsamples ≤ 0 || tsum ≤ zero(T)) && return zero(T)
    return -T(2) * nsamples * log(tsum / nsamples)
end

@inline function nodescore(
    ::Type{Tweedie{P}},
    tsum::T,
    nsamples::Int
) where {P,T<:AbstractFloat}
    (nsamples ≤ 0 || tsum ≤ zero(T)) && return zero(T)
    μ = tsum / nsamples
    return -T(2) * tweedie_c(P) * nsamples * μ^(T(2) - P)
end

# @inline function nodescore(::Poisson, s::Exposure{T}) where {T}
#     (s.wt ≤ zero(T) || s.wd ≤ zero(T)) && return zero(T)
#     return T(2) * s.wd * log(s.wd / s.wt)
# end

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
    (lsum ≤ zero(T) || rsum ≤ zero(T)) && return typemin(T)
    score = -T(2) * (nl * log(lsum / nl) + nr * log(rsum / nr))
    return score - nodescore(L, tsum, nsamples)
end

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
    (lsum ≤ zero(T) || rsum ≤ zero(T)) && return typemin(T)
    c = tweedie_c(P)
    e = T(2) - P
    score = -T(2) * c * (nl * (lsum / nl)^e + nr * (rsum / nr)^e)
    return score - nodescore(L, tsum, nsamples)
end

# @inline function splitscore(::Poisson, l::Exposure{T}, r::Exposure{T}) where {T}
#     (l.wt ≤ zero(T) || r.wt ≤ zero(T)) && return typemin(T)
#     acc = zero(T)
#     l.wd > zero(T) && (acc += l.wd * log(l.wd / l.wt))
#     r.wd > zero(T) && (acc += r.wd * log(r.wd / r.wt))
#     return T(2) * acc
# end
