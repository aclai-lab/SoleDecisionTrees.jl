# ---------------------------------------------------------------------------------------- #
#                                  max_features encoding                                   #
# ---------------------------------------------------------------------------------------- #
# The number of features tried at each split (Breiman's `mtry`, scikit-learn's
# `max_features`) is given by the user as a rule that can only be resolved once the
# number of features is known, at fit time. Each rule is a subtype of
# `AbstractFeatsMethod`, and the setups store the rule's type, not an instance. The
# value of a parametric rule (`FracFeats{f}`, `NFeats{k}`) is carried as a type
# parameter, so the setups stay `isbits`, building one never allocates, and
# `max_features` resolves the rule by dispatch at compile time:
#
#   rule              user input                features tried at a node of p features
#   ---------------   -----------------------   ---------------------------------------
#   AllFeats          :all / nothing            p
#   SqrtFeats         :sqrt                     max(1, floor(√p))
#   Log2Feats         :log2                     max(1, floor(log2 p))
#   ThirdFeats        :third                    max(1, floor(p / 3))
#   FracFeats{f}      a fraction f in (0, 1]    max(1, floor(f · p))
#   NFeats{k}         an integer count k ≥ 1    min(k, p)
#
# `:sqrt` is Breiman's default for classification, `:third` is the default of R's
# `randomForest` for regression (Liaw & Wiener, 2002), `:log2` and the fraction are
# accepted by scikit-learn.

"""
    AllFeats <: AbstractFeatsMethod

Try every feature at each split: `p` features at a node of `p` features. This is a
plain decision tree, with no feature subsampling. It corresponds to `:all` or
`nothing` as user input.

See also [`SqrtFeats`](@ref), [`Log2Feats`](@ref), [`ThirdFeats`](@ref),
[`FracFeats`](@ref), [`NFeats`](@ref).
"""
struct AllFeats <: AbstractFeatsMethod end

"""
    SqrtFeats <: AbstractFeatsMethod

Try `max(1, floor(√p))` features at each split, drawn at random from the `p`
available. It corresponds to `:sqrt` as user input and is Breiman's default for
classification forests.

See also [`AllFeats`](@ref), [`Log2Feats`](@ref), [`ThirdFeats`](@ref),
[`FracFeats`](@ref), [`NFeats`](@ref).
"""
struct SqrtFeats <: AbstractFeatsMethod end

"""
    Log2Feats <: AbstractFeatsMethod

Try `max(1, floor(log2(p)))` features at each split, drawn at random from the `p`
available. It corresponds to `:log2` as user input, as accepted by scikit-learn.

See also [`AllFeats`](@ref), [`SqrtFeats`](@ref), [`ThirdFeats`](@ref),
[`FracFeats`](@ref), [`NFeats`](@ref).
"""
struct Log2Feats <: AbstractFeatsMethod end

"""
    ThirdFeats <: AbstractFeatsMethod

Try `max(1, floor(p / 3))` features at each split, drawn at random from the `p`
available. It corresponds to `:third` as user input and is the default of R's
`randomForest` for regression (Liaw & Wiener, 2002).

See also [`AllFeats`](@ref), [`SqrtFeats`](@ref), [`Log2Feats`](@ref),
[`FracFeats`](@ref), [`NFeats`](@ref).
"""
struct ThirdFeats <: AbstractFeatsMethod end

"""
    FracFeats{f} <: AbstractFeatsMethod
    FracFeats(f::Real) -> Type{FracFeats{f}}

Try a fraction `f` of the features at each split: `max(1, floor(f * p))` features,
drawn at random from the `p` available. The fraction is stored as the type parameter
`f`, so the rule is resolved at compile time.

The constructor checks that `0 < f ≤ 1` and returns the type `FracFeats{f}`, not an
instance, since that is what the setups store.

# Example
```julia
julia> FracFeats(0.3)
FracFeats{0.3}
```

See also [`NFeats`](@ref), [`AllFeats`](@ref), [`SqrtFeats`](@ref).
"""
struct FracFeats{v} <: AbstractFeatsMethod end
function FracFeats(v::Real)
    0 < v ≤ 1 || throw(ArgumentError("a fractional max_features must lie in " *
        "(0, 1], got $v."))
    return FracFeats{v}
end

"""
    NFeats{k} <: AbstractFeatsMethod
    NFeats(k::Int) -> Type{NFeats{k}}

Try a fixed number `k` of features at each split: `min(k, p)` features, drawn at
random from the `p` available. The count is stored as the type parameter `k`, so the
rule is resolved at compile time.

The constructor checks that `k ≥ 1` and returns the type `NFeats{k}`, not an
instance, since that is what the setups store.

# Example
```julia
julia> NFeats(5)
NFeats{5}
```

See also [`FracFeats`](@ref), [`AllFeats`](@ref), [`SqrtFeats`](@ref).
"""
struct NFeats{v} <: AbstractFeatsMethod end
function NFeats(v::Int)
    v ≥ 1 || throw(ArgumentError("max_features must be at least 1, got $v."))
    return NFeats{v}
end

@inline encode_max_feats(::Type{AllFeats}, nfeats::Int) = nfeats
@inline encode_max_feats(::Type{SqrtFeats}, nfeats::Int) = floor(Int, sqrt(nfeats))
@inline encode_max_feats(::Type{Log2Feats}, nfeats::Int) = floor(Int, log2(nfeats))
@inline encode_max_feats(::Type{ThirdFeats}, nfeats::Int) = nfeats ÷ 3

@inline encode_max_feats(::Type{FracFeats{V}}, nfeats::Int) where V = floor(Int, V * nfeats)
@inline encode_max_feats(::Type{NFeats{V}}, ::Int) where V = V

# ---------------------------------------------------------------------------------------- #
#                                     feature sampler                                      #
# ---------------------------------------------------------------------------------------- #
#     FeatureSampler{R<:AbstractRNG}

# Chooses the features a node's split search tries, in order.

# When `mtry` is the number of features, every feature is tried in its natural order
# `1, 2, …, p` and the random number generator is never used, so a single tree fitted
# with the default `max_features=:all` is deterministic and identical to one fitted
# without a sampler.

# Otherwise the features are drawn without replacement by a lazy Fisher-Yates shuffle
# of `features`: the `k`-th call to `drawfeature!` swaps a uniformly chosen feature
# among the ones not yet drawn at this node into position `k` and returns it. The
# shuffle needs no reset between nodes, since any permutation is a valid starting
# point, and it allocates nothing.

# The split search keeps drawing past `mtry` features while it has not found a valid
# split, as scikit-learn does, and constant features do not count towards `mtry`.
# See the split functions.

# Fields
# - `features::Vector{Int}`: a permutation of `1:p`, shuffled in place.
# - `mtry::Int`: number of non-constant features to try at each node.
struct FeatureSampler
    features::Vector{Int}
    mtry::Int

    @inline FeatureSampler(nfeats::Int, mtry::Int) = new(collect(1:nfeats), mtry)
end

# @inline exhaustive(fs::FeatureSampler) = fs.mtry ≥ length(fs.features)

# the feature tried at the `k`-th draw of the current node
# @inline function drawfeature!(fs::FeatureSampler, k::Int)
#     exhaustive(fs) && return k
#     n = length(fs.features)
#     @inbounds begin
#         j = rand(fs.rng, k:n)
#         fs.features[k], fs.features[j] = fs.features[j], fs.features[k]
#         return fs.features[k]
#     end
# end