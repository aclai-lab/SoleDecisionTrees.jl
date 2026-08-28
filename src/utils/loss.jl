# ---------------------------------------------------------------------------- #
#                              classification                                  #
# ---------------------------------------------------------------------------- #
struct ZeroOne <: LossFunction end
struct Gini <: LossFunction end
struct Entropy <: LossFunction end

(::ZeroOne)(observed, expected) = 1.0 - maximum(observed) / expected
(::Gini)(observed, expected) = gini(observed, expected)
(::Entropy)(observed, expected) = entropy(observed, expected)

@inline function gini(
    observed::Vector{T},
    expected::T
) where {T<:AbstractFloat}
    s = zero(T)
    for k in observed
        s += k * (expected - k)
    end
    return s / (expected * expected)
end

@inline function entropy(
    observed::Vector{T},
    expected::T
) where {T<:AbstractFloat}
    s = zero(T)
    for k in observed
        k > zero(T) && (s += k * log(k))
    end
    return log(expected) - s / expected
end

# ---------------------------------------------------------------------------- #
#                                 regression                                   #
# ---------------------------------------------------------------------------- #
struct Anova <: LossFunction end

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