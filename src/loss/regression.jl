# ---------------------------------------------------------------------------- #
#                                 regression                                   #
# ---------------------------------------------------------------------------- #
# struct Anova <: RegressionLoss end

(::Anova)(observed, expected) = anova(observed, expected)

@inline function anova(
    observed::Vector{T},
    expected::T
) where {T<:Float32}
    s  = zero(T)
    ss = zero(T)
    for y in observed
        s  += y
        ss += y * y
    end
    return ss / expected - (s / expected)^2
end

# # ---------------------------------------------------------------------------- #
# #                                  Anova                                       #
# # ---------------------------------------------------------------------------- #
# # risk is Σw(y-μ)² = Σwy² - (Σwy)²/Σw. the Σwy² half is the same for a parent as
# # for its two children, so only (Σwy)²/Σw enters a split comparison.
# @inline nodescore(::Anova, s::WSum{T}) where {T} =
#     s.w > zero(T) ? s.wy * s.wy / s.w : zero(T)

# @inline function splitscore(::Anova, l::WSum{T}, r::WSum{T}) where {T}
#     (l.w ≤ zero(T) || r.w ≤ zero(T)) && return typemin(T)
#     return l.wy * l.wy / l.w + r.wy * r.wy / r.w
# end

# # Σwy² is the parameter-free half of the squared error; it is accumulated during
# # the node's single summarising pass rather than recovered by a second one.
# Base.@propagate_inbounds @inline riskterm(::Union{Anova,FriedmanMSE}, ctx::NodeCtx, i::Integer) =
#     (@inbounds y = ctx.yf[i]; y * y)

# @inline function noderisk(::Anova, s::WSum{T}, racc::T) where {T}
#     s.w ≤ zero(T) && return zero(T)
#     return max(zero(T), racc - s.wy * s.wy / s.w)
# end

# # ---------------------------------------------------------------------------- #
# #                               FriedmanMSE                                    #
# # ---------------------------------------------------------------------------- #
# # the score IS the improvement, so there is nothing to subtract.
# @inline nodescore(::FriedmanMSE, ::WSum{T}) where {T} = zero(T)

# @inline function splitscore(::FriedmanMSE, l::WSum{T}, r::WSum{T}) where {T}
#     (l.w ≤ zero(T) || r.w ≤ zero(T)) && return typemin(T)
#     d = l.wy / l.w - r.wy / r.w
#     return l.w * r.w * d * d / (l.w + r.w)
# end

# @inline noderisk(::FriedmanMSE, s::WSum{T}, racc::T) where {T} =
#     noderisk(Anova(), s, racc)

# # ---------------------------------------------------------------------------- #
# #                                  Gamma                                       #
# # ---------------------------------------------------------------------------- #
# # deviance is 2Σw[log(μ/y) + y/μ - 1]; at the fitted mean the middle term sums to
# # Σw, cancelling the -1, leaving 2[Σw·log μ - Σw·log y]. the Σw·log y half is
# # split-invariant, so only Σw·log μ is scored — one logarithm per side, not one
# # per observation.
# @inline function nodescore(::Gamma, s::WSum{T}) where {T}
#     (s.w ≤ zero(T) || s.wy ≤ zero(T)) && return zero(T)
#     return -T(2) * s.w * log(s.wy / s.w)
# end

# @inline function splitscore(::Gamma, l::WSum{T}, r::WSum{T}) where {T}
#     (l.w ≤ zero(T) || r.w ≤ zero(T)) && return typemin(T)
#     (l.wy ≤ zero(T) || r.wy ≤ zero(T)) && return typemin(T)
#     return -T(2) * (l.w * log(l.wy / l.w) + r.w * log(r.wy / r.w))
# end

# Base.@propagate_inbounds @inline function riskterm(::Gamma, ctx::NodeCtx, i::Integer)
#     @inbounds y = ctx.yf[i]
#     return y > zero(y) ? log(y) : zero(y)
# end

# @inline function noderisk(::Gamma, s::WSum{T}, racc::T) where {T}
#     (s.w ≤ zero(T) || s.wy ≤ zero(T)) && return zero(T)
#     return max(zero(T), T(2) * (s.w * log(s.wy / s.w) - racc))
# end

# # ---------------------------------------------------------------------------- #
# #                                 Tweedie                                      #
# # ---------------------------------------------------------------------------- #
# # deviance is 2Σw[ y^(2-p)/((1-p)(2-p)) - y·μ^(1-p)/(1-p) + μ^(2-p)/(2-p) ].
# # at the fitted mean the two μ terms collapse to c·Σw·μ^(2-p) with
# # c = 1/(2-p) - 1/(1-p) > 0, and the y^(2-p) term is split-invariant.
# @inline tweedie_c(::Type{T}, p::T) where {T} = one(T) / (T(2) - p) - one(T) / (one(T) - p)

# @inline function nodescore(::Tweedie{P}, s::WSum{T}) where {P,T}
#     (s.w ≤ zero(T) || s.wy ≤ zero(T)) && return zero(T)
#     p = T(P)
#     μ = s.wy / s.w
#     return -T(2) * tweedie_c(T, p) * s.w * μ^(T(2) - p)
# end

# @inline function splitscore(::Tweedie{P}, l::WSum{T}, r::WSum{T}) where {P,T}
#     (l.w ≤ zero(T) || r.w ≤ zero(T)) && return typemin(T)
#     (l.wy < zero(T) || r.wy < zero(T)) && return typemin(T)
#     p = T(P)
#     c = tweedie_c(T, p)
#     e = T(2) - p
#     return -T(2) * c * (l.w * (l.wy / l.w)^e + r.w * (r.wy / r.w)^e)
# end

# Base.@propagate_inbounds @inline function riskterm(::Tweedie{P}, ctx::NodeCtx, i::Integer) where {P}
#     @inbounds y = ctx.yf[i]
#     e = oftype(y, 2) - oftype(y, P)
#     return y > zero(y) ? y^e : zero(y)
# end

# @inline function noderisk(::Tweedie{P}, s::WSum{T}, racc::T) where {P,T}
#     (s.w ≤ zero(T) || s.wy ≤ zero(T)) && return zero(T)
#     p = T(P)
#     e = T(2) - p
#     μ = s.wy / s.w
#     dev = T(2) * (racc / ((one(T) - p) * e) + tweedie_c(T, p) * s.w * μ^e)
#     return max(zero(T), dev)
# end

# # ---------------------------------------------------------------------------- #
# #                                 Poisson                                      #
# # ---------------------------------------------------------------------------- #
# # deviance is 2[Σw·d·log(d/t) - D·log λ] at the fitted rate λ = D/T; the first
# # half is split-invariant.
# @inline function nodescore(::Poisson, s::Exposure{T}) where {T}
#     (s.wt ≤ zero(T) || s.wd ≤ zero(T)) && return zero(T)
#     return T(2) * s.wd * log(s.wd / s.wt)
# end

# @inline function splitscore(::Poisson, l::Exposure{T}, r::Exposure{T}) where {T}
#     (l.wt ≤ zero(T) || r.wt ≤ zero(T)) && return typemin(T)
#     acc = zero(T)
#     l.wd > zero(T) && (acc += l.wd * log(l.wd / l.wt))
#     r.wd > zero(T) && (acc += r.wd * log(r.wd / r.wt))
#     return T(2) * acc
# end

# Base.@propagate_inbounds @inline function riskterm(::Poisson, ctx::NodeCtx, i::Integer)
#     @inbounds y = ctx.yf[i]
#     y ≤ zero(y) && return zero(y)
#     t = gete(ctx.ef, i)
#     return y * log(y / t)
# end

# @inline function noderisk(::Poisson, s::Exposure{T}, racc::T) where {T}
#     (s.wt ≤ zero(T) || s.wd ≤ zero(T)) && return zero(T)
#     return max(zero(T), T(2) * (racc - s.wd * log(s.wd / s.wt)))
# end