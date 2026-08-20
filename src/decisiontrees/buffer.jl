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
# `wf`: sample weights for the samples in the current node region.
# `idxs`
# `nc`: weighted class counts for the current node.
# `ncl`: weighted class counts for the left candidate branch.
# `ncr`: weighted class counts for the right candidate branch.
mutable struct BufferState{M,R,T}
    Xf::Vector{T}
    yf::Vector{R}
    wf::Vector{T}
    idxs::Vector{R}
    nc::Vector{T}
    ncl::Vector{T}
    ncr::Vector{T}

    function BufferState{M,R,T}(
        nobs::Integer,
        nclasses::Integer
    ) where {M<:Classifier,R,T}
        new{M,R,T}(
            Vector{T}(undef, nobs),
            Vector{R}(undef, nobs),
            Vector{T}(undef, nobs),
            Vector{R}(undef, nobs),
            Vector{T}(undef, nclasses),
            Vector{T}(undef, nclasses),
            Vector{T}(undef, nclasses)
        )
    end

    function BufferState{M,R,T}(
        nobs::Integer
    ) where {M<:Regressor,R,T}
        new{M,R,T}(
            Vector{T}(undef, nobs),
            Vector{R}(undef, nobs),
            Vector{T}(undef, nobs),
            Vector{R}(undef, nobs)
        )
    end
end
