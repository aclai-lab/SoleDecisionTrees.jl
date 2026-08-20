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
    wf::Vector{R}
    idxs::Vector{R}
    nc::Vector{R}
    ncl::Vector{R}
    ncr::Vector{R}

    function BufferState{M,R,T}(
        nobs::Int,
        nclasses::Int=0
    ) where {M<:AbstractMethod,R<:Unsigned,T<:Float}
        Xf = Vector{T}(undef, nobs)
        yf = Vector{R}(undef, nobs)
        wf = Vector{R}(undef, nobs)
        idxs = Vector{R}(undef, nobs)

        if M == Classifier
            nc = Vector{R}(undef, nclasses)
            ncl = Vector{R}(undef, nclasses)
            ncr = Vector{R}(undef, nclasses)
            new{M,R,T}(Xf, yf, wf, idxs, nc, ncl, ncr)
        else
            new{M,R,T}(Xf, yf, wf, idxs)
        end
    end
end
