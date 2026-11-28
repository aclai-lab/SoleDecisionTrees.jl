# ---------------------------------------------------------------------------- #
#                    buffer structures for decision trees                      #
# ---------------------------------------------------------------------------- #
# temporary working buffers used while evaluating a split candidate for a node.

# this struct preallocates arrays for weighted class counts, feature values,
# labels, and sample weights so that the split search can reuse memory
# efficiently during training.

# fields
# `Xf`: feature values for the samples in the current node region.
# `yf`: class labels for the samples in the current node region.
# `idxs`: sample indices for the current node region.
# `nc`: weighted class counts for the current node.
# `ncl`: weighted class counts for the left candidate branch.
# `ncr`: weighted class counts for the right candidate branch.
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

