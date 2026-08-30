# ---------------------------------------------------------------------------- #
#                           initial loss functions                             #
# ---------------------------------------------------------------------------- #
@inline (::Gini)(nc::Vector{T}, nt::T, _) where {T<:AbstractFloat} =
    gini(nc, nt)
@inline (::Entropy)(nc::Vector{T}, nt::T, _) where {T<:AbstractFloat} =
    entropy(nc, nt)
@inline (::DKM)(nc::Vector{T}, nt::T, _) where {T<:AbstractFloat} =
    dkm(nc, nt)
@inline (::Twoing)(nc::Vector{T}, nt::T, _) where {T<:AbstractFloat} =
    gini(nc, nt)
@inline (::Hellinger)(nc::Vector{T}, nt::T, _) where {T<:AbstractFloat} =
    gini(nc, nt)
@inline (::Tsallis)(nc::Vector{T}, nt::T, q::T) where {T<:AbstractFloat} =
    tsallis(nc, nt, q)
@inline (::Renyi)(nc::Vector{T}, nt::T, q::T) where {T<:AbstractFloat} =
    renyi(nc, nt, q)

# ---------------------------------------------------------------------------- #
function gini(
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

function entropy(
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

function dkm(
    nc::Vector{T},
    nt::T
) where {T<:AbstractFloat}
    nt ≤ zero(T) && return zero(T)
    @inbounds p = clamp(nc[1] / nt, zero(T), one(T))
    return T(2) * sqrt(p * (one(T) - p))
end

function tsallis(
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

function renyi(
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

# ---------------------------------------------------------------------------- #
#                            split loss functions                              #
# ---------------------------------------------------------------------------- #
@inline (::Gini)(
    ncl::Vector{T},
    ncr::Vector{T},
    nl::T,
    nr::T,
    _
) where {T<:AbstractFloat} = -(nl * gini(ncl, nl) + nr * gini(ncr, nr))

@inline (::Entropy)(
    ncl::Vector{T},
    ncr::Vector{T},
    nl::T,
    nr::T,
    _
) where {T<:AbstractFloat} = -(nl * entropy(ncl, nl) + nr * entropy(ncr, nr))

@inline (::DKM)(
    ncl::Vector{T},
    ncr::Vector{T},
    nl::T,
    nr::T,
    _
) where {T<:AbstractFloat} = -(nl * dkm(ncl, nl) + nr * dkm(ncr, nr))

@inline (::Twoing)(
    ncl::Vector{T},
    ncr::Vector{T},
    nl::T,
    nr::T,
    _
) where {T<:AbstractFloat} = twoing(ncl, ncr, nl, nr)

@inline (::Hellinger)(
    ncl::Vector{T}, ncr::Vector{T},
    _, _, _
) where {T<:AbstractFloat} = hellinger(ncl, ncr)
@inline (::Tsallis)(
    ncl::Vector{T},
    ncr::Vector{T},
    nl::T,
    nr::T,
    q::T
) where {T<:AbstractFloat} = 
    -(nl * tsallis(ncl, nl, q) + nr * tsallis(ncr, nr, q))

@inline (::Renyi)(
    ncl::Vector{T},
    ncr::Vector{T},
    nl::T,
    nr::T,
    q::T
) where {T<:AbstractFloat} = -(nl * renyi(ncl, nl, q) + nr * renyi(ncr, nr, q))

# ---------------------------------------------------------------------------- #
function twoing(
    ncl::Vector{T},
    ncr::Vector{T},
    nl::T,
    nr::T
) where {T<:AbstractFloat}
    (nl ≤ zero(T) || nr ≤ zero(T)) && return zero(T)
    nt = nl + nr
    s = zero(T)
    @inbounds for k in eachindex(ncl)
        s += abs(ncl[k] / nl - ncr[k] / nr)
    end
    return (nl * nr) / (nt * nt) * (s * s) / T(4)
end

function hellinger(
    ncl::Vector{T},
    ncr::Vector{T}
) where {T<:AbstractFloat}
    @inbounds begin
        npos = ncl[1] + ncr[1]
        nneg = ncl[2] + ncr[2]
        (npos ≤ zero(T) || nneg ≤ zero(T)) && return typemin(T)
        a = sqrt(max(zero(T), ncl[1] / npos)) -
            sqrt(max(zero(T), ncl[2] / nneg))
        b = sqrt(max(zero(T), ncr[1] / npos)) -
            sqrt(max(zero(T), ncr[2] / nneg))
    end
    return a * a + b * b
end

# ---------------------------------------------------------------------------- #
#                            split gain functions                              #
# ---------------------------------------------------------------------------- #
# a split loss ranks the candidate splits of a node, so only the ordering it
# induces matters. the gain is added to the node impurity instead, to obtain the
# decrease that `min_purity_increase` is compared against, so it has to live on
# the impurity scale.

# an additive impurity scores a split as minus its weighted child impurity,
# which is already the decrease the split buys: the gain is the score itself.
@inline gain(
    ::L,
    score::T,
    ::Vector{T},
    ::Vector{T},
    ::T,
    ::T
) where {L<:ClassificationLoss,T<:AbstractFloat} = score

# twoing and hellinger score on a scale of their own — a class separation and a
# distance, neither an impurity — so their gain reverts to gini, the impurity
# they already report per node. that keeps one meaning for
# `min_purity_increase` across every rule in the package.
@inline gain(
    ::Union{Twoing,Hellinger},
    ::T,
    ncl::Vector{T},
    ncr::Vector{T},
    nl::T,
    nr::T
) where {T<:AbstractFloat} = -(nl * gini(ncl, nl) + nr * gini(ncr, nr))
