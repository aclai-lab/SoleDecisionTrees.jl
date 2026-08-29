# ---------------------------------------------------------------------------- #
#                              classification                                  #
# ---------------------------------------------------------------------------- #
(::ZeroOne)(nc, nt) = 1.0 - maximum(nc) / nt
(::Gini)(nc, nt) = gini(nc, nt)
(::Entropy)(nc, nt) = entropy(nc, nt)

@inline function gini(
    nc::Vector{T},
    nt::T
) where {T<:AbstractFloat}
    s = zero(T)
    @inbounds for k in nc
        s += k * (nt - k)
    end
    return s / (nt * nt)
end

@inline function entropy(
    nc::Vector{T},
    nt::T
) where {T<:AbstractFloat}
    nt ≤ zero(T) && return zero(T)
    acc = zero(T)
    @inbounds for k in nc
        k > zero(T) && (acc += k * log(k))
    end
    return log(nt) - acc / nt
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