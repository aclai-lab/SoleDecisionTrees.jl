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
# `nsum`: sum of nc.
# `node`: buffer node.
mutable struct ClassificationBuffer{
    L<:ClassificationLoss,
    R<:Unsigned,
    T<:AbstractFloat
}
    Xf::Vector{T}
    yf::Vector{R}
    idxs::Vector{R}
    nc::Vector{T}
    ncl::Vector{T}
    ncr::Vector{T}
    nsum::T
    node::BufferNode{R,T}

    function ClassificationBuffer{L,R,T}(
        nobs::R,
        nclasses::R,
        nfeats::R
    ) where {L<:ClassificationLoss,R<:Unsigned,T<:AbstractFloat}
        new{L,R,T}(
            Vector{T}(undef, nobs),
            Vector{R}(undef, nobs),
            Vector(one(R):nobs),
            Vector{T}(undef, nclasses),
            Vector{T}(undef, nclasses),
            Vector{T}(undef, nclasses),
            zero(T),
            BufferNode{R,T}(trues(nfeats), one(R):nobs, zero(R))
        )
    end
end

mutable struct RegressionBuffer{L<:RegressionLoss,R<:Unsigned,T<:AbstractFloat}
    Xf::Vector{T}
    yf::Vector{T}
    idxs::Vector{R}
    tsum::T
    tssq::T
    lsum::T
    rsum::T
    node::BufferNode{R,T}

    function RegressionBuffer{L,R,T}(
        nobs::R,
        nfeats::R
    ) where {L<:RegressionLoss,R<:Unsigned,T<:AbstractFloat}
        new{L,R,T}(
            Vector{T}(undef, nobs),
            Vector{T}(undef, nobs),
            Vector(one(R):nobs),
            zero(T),
            zero(T),
            zero(T),
            zero(T),
            BufferNode{R,T}(trues(nfeats), one(R):nobs, zero(R))
        )
    end
end

