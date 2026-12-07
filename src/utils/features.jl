# ---------------------------------------------------------------------------------------- #
#                                  max_features encoding                                   #
# ---------------------------------------------------------------------------------------- #
# The number of features tried at each split (Breiman's `mtry`, scikit-learn's
# `max_features`) is given by the user as a rule that can only be resolved once the
# number of features is known, at fit time. Each rule is a subtype of
# `AbstractFeatsMethod`, and the setups store the rule's type, not an instance. The
# value of a parametric rule (`Frac{f}`, `NFeats{k}`) is carried as a type
# parameter, so building a setup never allocates, and `max_feats` resolves the rule
# by dispatch:
#
#   rule              features tried at a node of p features
#   ---------------   ---------------------------------------
#   AllFeats               p
#   Sqrt              max(1, floor(√p))
#   Log2              max(1, floor(log2 p))
#   Third             max(1, floor(p / 3))
#   Frac(f)           max(1, floor(f · p)),  f in (0, 1]
#   NFeats(k)         min(k, p),             k ≥ 1
#
# `max_feats` returns the raw formula; `FeatureSampler` clamps it to `1:p`, which
# gives the bounds in the table. `Sqrt` is Breiman's default for classification,
# `Third` the default of R's `randomForest` for regression (Liaw & Wiener, 2002),
# `Log2` and the fraction are accepted by scikit-learn.

"""
    AllFeats <: AbstractFeatsMethod

Try every feature at each split: `p` features at a node of `p` features. This is a
plain decision tree, with no feature subsampling, and the default of both setups.

See also [`Sqrt`](@ref), [`Log2`](@ref), [`Third`](@ref),
[`Frac`](@ref), [`NFeats`](@ref).
"""
struct AllFeats <: AbstractFeatsMethod end

"""
    Sqrt <: AbstractFeatsMethod

Try `max(1, floor(√p))` features at each split, drawn at random from the `p`
available. It is Breiman's default for classification forests.

See also [`AllFeats`](@ref), [`Log2`](@ref), [`Third`](@ref),
[`Frac`](@ref), [`NFeats`](@ref).
"""
struct Sqrt <: AbstractFeatsMethod end

"""
    Log2 <: AbstractFeatsMethod

Try `max(1, floor(log2(p)))` features at each split, drawn at random from the `p`
available, as scikit-learn's `max_features="log2"`.

See also [`AllFeats`](@ref), [`Sqrt`](@ref), [`Third`](@ref),
[`Frac`](@ref), [`NFeats`](@ref).
"""
struct Log2 <: AbstractFeatsMethod end

"""
    Third <: AbstractFeatsMethod

Try `max(1, floor(p / 3))` features at each split, drawn at random from the `p`
available. It is the default of R's `randomForest` for regression (Liaw & Wiener,
2002).

See also [`AllFeats`](@ref), [`Sqrt`](@ref), [`Log2`](@ref),
[`Frac`](@ref), [`NFeats`](@ref).
"""
struct Third <: AbstractFeatsMethod end

"""
    Frac{f} <: AbstractFeatsMethod
    Frac(f::Real) -> Type{Frac{f}}

Try a fraction `f` of the features at each split: `max(1, floor(f * p))` features,
drawn at random from the `p` available. The fraction is stored as the type parameter
`f`.

The constructor checks that `0 < f ≤ 1` and returns the type `Frac{f}`, not an
instance, since that is what the setups store.

# Example
```julia
julia> Frac(0.3)
Frac{0.3}
```

See also [`NFeats`](@ref), [`AllFeats`](@ref), [`Sqrt`](@ref).
"""
struct Frac{v} <: AbstractFeatsMethod end
function Frac(v::Real)
    0 < v ≤ 1 || throw(ArgumentError("a fractional max_features must lie in " *
        "(0, 1], got $v."))
    return Frac{v}
end

"""
    NFeats{k} <: AbstractFeatsMethod
    NFeats(k::Int) -> Type{NFeats{k}}

Try a fixed number `k` of features at each split: `min(k, p)` features, drawn at
random from the `p` available. The count is stored as the type parameter `k`.

The constructor checks that `k ≥ 1` and returns the type `NFeats{k}`, not an
instance, since that is what the setups store.

# Example
```julia
julia> NFeats(5)
NFeats{5}
```

See also [`Frac`](@ref), [`AllFeats`](@ref), [`Sqrt`](@ref).
"""
struct NFeats{v} <: AbstractFeatsMethod end
function NFeats(v::Int)
    v ≥ 1 || throw(ArgumentError("max_features must be at least 1, got $v."))
    return NFeats{v}
end

@inline max_feats(::Type{AllFeats}, nfeats::Int) = nfeats
@inline max_feats(::Type{Sqrt}, nfeats::Int) = floor(Int, sqrt(nfeats))
@inline max_feats(::Type{Log2}, nfeats::Int) = floor(Int, log2(nfeats))
@inline max_feats(::Type{Third}, nfeats::Int) = nfeats ÷ 3

@inline max_feats(::Type{Frac{V}}, nfeats::Int) where V = floor(Int, V * nfeats)
@inline max_feats(::Type{NFeats{V}}, ::Int) where V = V

# ---------------------------------------------------------------------------------------- #
#                                     feature sampler                                      #
# ---------------------------------------------------------------------------------------- #
#     FeatureSampler

# Chooses the features a node's split search tries, in order. One sampler is built per
# tree and shared by all its nodes.

# The features are drawn without replacement by a lazy Fisher-Yates shuffle of
# `features`: the `k`-th call to `drawfeature!` swaps a uniformly chosen feature among
# the ones not yet drawn at this node into position `k` and returns it. The shuffle
# needs no reset between nodes, since any permutation is a valid starting point, and
# it allocates nothing. The generator is passed to each call, not stored, so a forest
# can give every tree its own.

# The draws are made even when `mtry` is the number of features (`AllFeats`): every
# feature is then tried, in a random order. The order only decides which of several
# equally good splits is kept (the first one found), so with `AllFeats` the seed matters
# only when two features tie for the best split.

# The split search tries `mtry` features, then keeps drawing while it has not found a
# valid split, until every feature has been tried (as scikit-learn does). See the
# split functions.

# Fields
# - `features::Vector{Int}`: a permutation of `1:p`, shuffled in place.
# - `mtry::Int`: number of features to try at each node, clamped to `1:p`.
struct FeatureSampler
    features::Vector{Int}
    mtry::Int

    @inline FeatureSampler(nfeats::Int, mtry::Int) =
        new(collect(1:nfeats), clamp(mtry, 1, max(nfeats, 1)))
end

# the feature tried at the `k`-th draw of the current node
@inline function drawfeature!(fs::FeatureSampler, k::Int, rng::AbstractRNG)
    n = length(fs.features)
    @inbounds begin
        j = rand(rng, k:n)
        fs.features[k], fs.features[j] = fs.features[j], fs.features[k]
        return fs.features[k]
    end
end

# ---------------------------------------------------------------------------------------- #
#                                      gatherfeature!                                      #
# ---------------------------------------------------------------------------------------- #
@inline function gatherfeature!(
    buffer::ClassificationBuffer{L,T},
    X::AbstractMatrix{T},
    region::UnitRange{Int},
    feature::Integer
) where {L,T<:AbstractFloat}
    fill!(buffer.ncl, zero(T))
    buffer.ncr[:] = buffer.nc
    @inbounds for (i,r) in enumerate(region)
        buffer.Xf[i] = X[buffer.idxs[r], feature]
    end
    return nothing
end

@inline function gatherfeature!(
    buffer::RegressionBuffer{L,T},
    X::AbstractMatrix{T},
    region::UnitRange{Int},
    feature::Integer
) where {L,T<:AbstractFloat}
    @inbounds for (i,r) in enumerate(region)
        buffer.Xf[i] = X[buffer.idxs[r], feature]
    end
    return nothing
end