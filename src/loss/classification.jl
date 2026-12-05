# ---------------------------------------------------------------------------------------- #
#                                     node impurity                                        #
# ---------------------------------------------------------------------------------------- #
function noderisk(
    ::Union{Type{Gini},Type{Twoing},Type{Hellinger}},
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

function noderisk(
    ::Type{Entropy},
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

function noderisk(
    ::Type{DKM},
    nc::Vector{T},
    nt::T
) where {T<:AbstractFloat}
    nt ≤ zero(T) && return zero(T)
    @inbounds p = clamp(nc[1] / nt, zero(T), one(T))
    return T(2) * sqrt(p * (one(T) - p))
end

function noderisk(
    ::Type{Tsallis{Q}},
    nc::Vector{T},
    nt::T
) where {Q,T<:AbstractFloat}
    nt ≤ zero(T) && return zero(T)
    # q → 1 limit of the family is Shannon entropy
    Q == one(T) && return noderisk(Entropy, nc, nt)
    s = zero(T)
    @inbounds for k in nc
        k > zero(T) && (s += (k / nt)^Q)
    end
    return (one(T) - s) / (Q - one(T))
end

function noderisk(
    ::Type{Renyi{Q}},
    nc::Vector{T},
    nt::T
) where {Q,T<:AbstractFloat}
    nt ≤ zero(T) && return zero(T)
    # q → 1 limit of the family is Shannon entropy
    Q == one(T) && return noderisk(Entropy, nc, nt)
    s = zero(T)
    @inbounds for k in nc
        k > zero(T) && (s += (k / nt)^Q)
    end
    return log(s) / (one(T) - Q)
end

# ---------------------------------------------------------------------------------------- #
#                                  split loss functions                                    #
# ---------------------------------------------------------------------------------------- #
@inline nodescore(
    ::Type{Gini},
    ncl::Vector{T},
    ncr::Vector{T},
    nl::T,
    nr::T
) where {T<:AbstractFloat} =
    -(nl * noderisk(Gini, ncl, nl) + nr * noderisk(Gini, ncr, nr))

@inline nodescore(
    ::Type{Entropy},
    ncl::Vector{T},
    ncr::Vector{T},
    nl::T,
    nr::T
) where {T<:AbstractFloat} =
    -(nl * noderisk(Entropy, ncl, nl) + nr * noderisk(Entropy, ncr, nr))

@inline nodescore(
    ::Type{DKM},
    ncl::Vector{T},
    ncr::Vector{T},
    nl::T,
    nr::T
) where {T<:AbstractFloat} =
    -(nl * noderisk(DKM, ncl, nl) + nr * noderisk(DKM, ncr, nr))

@inline nodescore(
    ::Type{Twoing},
    ncl::Vector{T},
    ncr::Vector{T},
    nl::T,
    nr::T
) where {T<:AbstractFloat} = twoing(ncl, ncr, nl, nr)

@inline nodescore(
    ::Type{Hellinger},
    ncl::Vector{T},
    ncr::Vector{T},
    _, _
) where {T<:AbstractFloat} = hellinger(ncl, ncr)

@inline nodescore(
    ::Type{Tsallis{Q}},
    ncl::Vector{T},
    ncr::Vector{T},
    nl::T,
    nr::T
) where {Q,T<:AbstractFloat} = 
    -(nl * noderisk(Tsallis{Q}, ncl, nl) + nr * noderisk(Tsallis{Q}, ncr, nr))

@inline nodescore(
    ::Type{Renyi{Q}},
    ncl::Vector{T},
    ncr::Vector{T},
    nl::T,
    nr::T
) where {Q,T<:AbstractFloat} =
    -(nl * noderisk(Renyi{Q}, ncl, nl) + nr * noderisk(Renyi{Q}, ncr, nr))

# ---------------------------------------------------------------------------------------- #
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

# ---------------------------------------------------------------------------------------- #
#                                  split gain functions                                    #
# ---------------------------------------------------------------------------------------- #
# a split loss ranks the candidate splits of a node, so only the ordering it
# induces matters. the gain is added to the node impurity instead, to obtain the
# decrease that `min_purity_increase` is compared against, so it has to live on
# the impurity scale.

# an additive impurity scores a split as minus its weighted child impurity,
# which is already the decrease the split buys: the gain is the score itself.
@inline gain(
    ::Type{L},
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
    ::Union{Type{Twoing},Type{Hellinger}},
    ::T,
    ncl::Vector{T},
    ncr::Vector{T},
    nl::T,
    nr::T
) where {T<:AbstractFloat} = nodescore(Gini, ncl, ncr, nl, nr)
