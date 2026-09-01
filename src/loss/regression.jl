# ---------------------------------------------------------------------------- #
#                                 risk terms                                   #
# ---------------------------------------------------------------------------- #
function riskterm(
    ::Union{Type{Anova},Type{FriedmanMSE}},
    buffer::RegressionBuffer{L,R,T},
    i::Int
) where {L<:RegressionLoss,R,T}
    y = buffer.yf[i]
    return y * y
end

function riskterm(
    ::Type{Gamma},
    buffer::RegressionBuffer{L,R,T},
    i::Int
) where {L<:RegressionLoss,R,T<:AbstractFloat}
    y = buffer.yf[i]
    return y > zero(T) ? log(y) : zero(T)
end

# Base.@propagate_inbounds @inline function riskterm(::Tweedie{P}, ctx::NodeCtx, i::Integer) where {P}
#     @inbounds y = ctx.yf[i]
#     e = oftype(y, 2) - oftype(y, P)
#     return y > zero(y) ? y^e : zero(y)
# end

# Base.@propagate_inbounds @inline function riskterm(::Poisson, ctx::NodeCtx, i::Integer)
#     @inbounds y = ctx.yf[i]
#     y ≤ zero(y) && return zero(y)
#     t = gete(ctx.ef, i)
#     return y * log(y / t)
# end

# ---------------------------------------------------------------------------- #
#                           initial loss functions                             #
# ---------------------------------------------------------------------------- #
(::Anova)(tsum, tssq, nsamples) = anova(tsum, tssq, nsamples)
(::FriedmanMSE)(tsum, tssq, nsamples) = anova(tsum, tssq, nsamples)
(::Gamma)(tsum, tssq, nsamples) = gamma(tsum, tssq, nsamples)
(::Tweedie{P})(tsum, tssq, nsamples) where P = tweedie(tsum, tssq, nsamples, P)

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

@inline tweedie_c(p::T) where {T} = one(T) / (T(2) - p) - one(T) / (one(T) - p)
function tweedie(
    tsum::T,
    tssq::T,
    nsamples::Int,
    p::T
) where {T<:AbstractFloat}
    (nsamples ≤ 0 || tsum ≤ zero(T)) && return zero(T)
    e = T(2) - p
    μ = tsum / nsamples
    dev = T(2) * (tssq / ((one(T) - p) * e) + tweedie_c(p) * nsamples * μ^e)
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

# ---------------------------------------------------------------------------- #
#                            split loss functions                              #
# ---------------------------------------------------------------------------- #
function (::Anova)(
    lsum::T,
    rsum::T,
    nl::Int,
    nr::Int
) where {T<:AbstractFloat}
    (nl ≤ 0 || nr ≤ 0) && return typemin(T)
    return lsum * lsum / nl + rsum * rsum / nr
end

function (::FriedmanMSE)(
    lsum::T,
    rsum::T,
    nl::Int,
    nr::Int
) where {T<:AbstractFloat}
    (nl ≤ 0 || nr ≤ 0) && return typemin(T)
    d = lsum / nl - rsum / nr
    return nl * nr * d * d / (nl + nr)
end


function (::Gamma)(
    lsum::T,
    rsum::T,
    nl::Int,
    nr::Int
) where {T<:AbstractFloat}
    (nl ≤ 0 || nr ≤ 0) && return typemin(T)
    (lsum ≤ zero(T) || rsum ≤ zero(T)) && return typemin(T)
    return -T(2) * (nl * log(lsum / nl) + nr * log(rsum / nr))
end

function (::Tweedie{P})(
    lsum::T,
    rsum::T,
    nl::Int,
    nr::Int
) where {T<:AbstractFloat,P}
    c = tweedie_c(P)
    e = T(2) - P
    return -T(2) * c * (nl * (lsum / nl)^e + nr * (rsum / nr)^e)
end

# @inline function splitscore(::Poisson, l::Exposure{T}, r::Exposure{T}) where {T}
#     (l.wt ≤ zero(T) || r.wt ≤ zero(T)) && return typemin(T)
#     acc = zero(T)
#     l.wd > zero(T) && (acc += l.wd * log(l.wd / l.wt))
#     r.wd > zero(T) && (acc += r.wd * log(r.wd / r.wt))
#     return T(2) * acc
# end
