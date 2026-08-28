# ---------------------------------------------------------------------------- #
#                                 regression                                   #
# ---------------------------------------------------------------------------- #
struct Anova <: RegressionLoss end

(::Anova)(observed, expected) = anova(observed, expected)

@inline function anova(
    observed::Vector{T},
    expected::T
) where {T<:AbstractFloat}
    s  = zero(T)
    ss = zero(T)
    for y in observed
        s  += y
        ss += y * y
    end
    return ss / expected - (s / expected)^2
end