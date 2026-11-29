# ---------------------------------------------------------------------------------------- #
#                          buffer structures for decision trees                            #
# ---------------------------------------------------------------------------------------- #
#     ClassificationBuffer{L<:ClassificationLoss,T<:AbstractFloat}

# Preallocated scratch memory used while growing a classification tree.

# One buffer is allocated per fit and shared by every node, so the split search
# does not allocate. `L` is the splitting criterion; it selects which `split!`
# method runs and is not used by the buffer itself. `T` is the floating-point
# type of the feature matrix and of the class weights.

# Fields
# - `Xf::Vector{T}`: the current candidate feature's values for the samples of the
#   node being split, indexed `1:length(region)` (relative to the node, not the
#   dataset). Sorted together with `idxs` while candidate thresholds are scanned.
#   Has length `nobs`, but only the first `length(region)` entries are used.
# - `yf::Vector{Int}`: class labels (integer codes in `1:nclasses`) of those same
#   samples, in the same order as `Xf` after sorting. Same length and indexing
#   as `Xf`.
# - `idxs::Vector{Int}`: a permutation of `1:nobs` that maps positions to rows of
#   `X`. It is reordered in place as the tree grows so that each node's samples
#   sit contiguously at `idxs[node.region]`; `partition!` moves the left child's
#   samples to the front of that range and the right child's to the back.
#   Initialised to `1:nobs`.
# - `nc::Vector{T}`: weighted class counts for the whole node, one entry per
#   class. Entry `k` is the sum of the class weight `w[k]` over the node's samples
#   of class `k`.
# - `ncl::Vector{T}`: weighted class counts on the left side of the threshold
#   currently being evaluated. Reset to zero for each candidate feature.
# - `ncr::Vector{T}`: weighted class counts on the right side of the threshold
#   currently being evaluated. Reset to a copy of `nc` for each candidate
#   feature, so that `ncl + ncr == nc` throughout the scan.

# Constructor
#     ClassificationBuffer{L,T}(nobs::Int, nclasses::Int)

# Allocates the buffer for a dataset of `nobs` samples and `nclasses` classes.
# Every field except `idxs` is left uninitialised.
struct ClassificationBuffer{L<:ClassificationLoss,T<:AbstractFloat}
    Xf::Vector{T}
    yf::Vector{Int}
    idxs::Vector{Int}
    nc::Vector{T}
    ncl::Vector{T}
    ncr::Vector{T}

    function ClassificationBuffer{L,T}(
        nobs::Int,
        nclasses::Int
    ) where {L<:ClassificationLoss,T<:AbstractFloat}
        new{L,T}(
            Vector{T}(undef, nobs),
            Vector{Int}(undef, nobs),
            Vector(1:nobs),
            Vector{T}(undef, nclasses),
            Vector{T}(undef, nclasses),
            Vector{T}(undef, nclasses)
        )
    end
end

#     RegressionBuffer{L<:RegressionLoss,T<:AbstractFloat}

# Preallocated scratch memory used while growing a regression tree.

# The regression counterpart of [`ClassificationBuffer`](@ref): one buffer per fit,
# shared by every node. It has no count vectors because the regression criteria
# use running sums of the targets, which are computed on the fly. `L` is the
# splitting criterion and only selects which `split!` method runs. `T` is the
# floating-point type of the features and targets.

# Fields
# - `Xf::Vector{T}`: the current candidate feature's values for the samples of the
#   node being split, indexed `1:length(region)` (relative to the node, not the
#   dataset). Sorted together with `idxs` while candidate thresholds are scanned.
#   Has length `nobs`, but only the first `length(region)` entries are used.
# - `yf::Vector{T}`: target values of those same samples, in the same order as
#   `Xf` after sorting, normalised to `(y - targetshift(L, m)) / targetscale(L, m)`
#   with `m` the node mean: centred for the squared-error losses, relative to
#   the mean for the deviances. Same length and indexing as `Xf`.
# - `idxs::Vector{Int}`: a permutation of `1:nobs` that maps positions to rows of
#   `X`. It is reordered in place as the tree grows so that each node's samples
#   sit contiguously at `idxs[node.region]`. Initialised to `1:nobs`.

# Constructor
#     RegressionBuffer{L,T}(nobs::Int)

# Allocates the buffer for a dataset of `nobs` samples. `Xf` and `yf` are left
# uninitialised.
struct RegressionBuffer{L<:RegressionLoss,T<:AbstractFloat}
    Xf::Vector{T}
    yf::Vector{T}
    idxs::Vector{Int}

    function RegressionBuffer{L,T}(
        nobs::Int,
    ) where {L<:RegressionLoss,T<:AbstractFloat}
        new{L,T}(
            Vector{T}(undef, nobs),
            Vector{T}(undef, nobs),
            Vector(1:nobs)
        )
    end
end

