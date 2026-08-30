# ---------------------------------------------------------------------------- #
#                              classification                                  #
# ---------------------------------------------------------------------------- #
(::Gini)(nc, nt, _) = gini(nc, nt)
(::Entropy)(nc, nt, _) = entropy(nc, nt)
(::DKM)(nc, nt, q) = dkm(nc, nt)
(::Tsallis)(nc, nt, q) = tsallis(nc, nt, q)
(::Renyi)(nc, nt, q) = renyi(nc, nt, q)

@inline function gini(
    nc::Vector{T},
    nt::T
) where {T<:AbstractFloat}
    nt ≤ zero(T) && return zero(T)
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

@inline function dkm(
    nc::Vector{T},
    nt::T
) where {T<:AbstractFloat}
    nt ≤ zero(T) && return zero(T)
    s = zero(T)
    @inbounds for k in nc
        k > zero(T) && (s += sqrt(k))
    end
    return max(zero(T), s * s / nt - one(T))
end

@inline function tsallis(
    nc::Vector{T},
    nt::T,
    q::T
) where {T<:AbstractFloat}
    nt ≤ zero(T) && return zero(T)
    q == one(T) && return entropy(nc, nt)
    s = zero(T)
    @inbounds for k in nc
        k > zero(T) && (s += (k / nt)^q)
    end
    return (one(T) - s) / (q - one(T))
end

@inline function renyi(
    nc::Vector{T},
    nt::T,
    q::T
) where {T<:AbstractFloat}
    nt ≤ zero(T) && return zero(T)
    q == one(T) && return entropy(nc, nt)
    s = zero(T)
    @inbounds for k in nc
        k > zero(T) && (s += (k / nt)^q)
    end
    return log(s) / (one(T) - q)
end

