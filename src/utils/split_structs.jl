# ---------------------------------------------------------------------------- #
#                split structure for decision trees classifier                 #
# ---------------------------------------------------------------------------- #
# temporary working buffers used while evaluating a split candidate for a node.

# this struct preallocates arrays for weighted class counts, feature values,
# labels, and sample weights so that the split search can reuse memory
# efficiently during training.

# fields
# `nc`: weighted class counts for the current node.
# `ncl`: weighted class counts for the left candidate branch.
# `ncr`: weighted class counts for the right candidate branch.
# `Xf`: feature values for the samples in the current node region.
# `yf`: class labels for the samples in the current node region.
# `wf`: sample weights for the samples in the current node region.
mutable struct SplitEvaluationState{S<:Float,T<:CLabel} <: AbstractSplit
    nc::Vector{T}
    ncl::Vector{T}
    ncr::Vector{T}
    Xf::Vector{S}
    yf::Vector{T}
    wf::Vector{T}

    function SplitEvaluationState(
        ::Matrix{S},
        ::Vector{T},
        ::Vector{S},
        nclasses::C,
        nobs::O
    ) where {S<:Float,T<:UInt16,C,O}
        nc = Vector{T}(undef, nclasses)
        ncl = Vector{T}(undef, nclasses)
        ncr = Vector{T}(undef, nclasses)
        Xf = Vector{S}(undef, nobs)
        yf = Vector{T}(undef, nobs)
        wf = Vector{T}(undef, nobs)

        new{S,T}(nc, ncl, ncr, Xf, yf, wf)
    end
end