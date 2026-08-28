# ---------------------------------------------------------------------------- #
#                              classification                                  #
# ---------------------------------------------------------------------------- #
(::ZeroOne)(observed, expected) = 1.0 - maximum(observed) / expected
(::Gini)(observed, expected) = gini(observed, expected)
(::Entropy)(observed, expected) = entropy(observed, expected)

@inline function gini(
    observed::Vector{T},
    expected::T
) where {T<:AbstractFloat}
    s = zero(T)
    @inbounds for k in observed
        s += k * (expected - k)
    end
    return s / (expected * expected)
end

@inline function entropy(
    observed::Vector{T},
    expected::T
) where {T<:AbstractFloat}
    expected ≤ zero(T) && return zero(T)
    acc = zero(T)
    @inbounds for k in observed
        k > zero(T) && (acc += k * log(k))
    end
    return log(expected) - acc / expected
end

# Base.@propagate_inbounds @inline function impurity(::Entropy, s::ClassCounts{T}) where {T}
#     n = s.n
#     n ≤ zero(T) && return zero(T)
#     acc = zero(T)
#     @inbounds for k in s.nc
#         k > zero(T) && (acc += k * log(k))
#     end
#     return log(n) - acc / n
# end