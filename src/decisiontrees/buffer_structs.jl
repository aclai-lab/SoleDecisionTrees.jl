# ---------------------------------------------------------------------------- #
#                    buffer structures for decision trees                      #
# ---------------------------------------------------------------------------- #
struct BufferConfig
    nobs::UInt32
    nfeats::UInt32
    classnames::CategoricalArray{String}
    vnames::Vector{String}

    function BufferConfig(
        nobs::Int,
        nfeats::Int,
        classnames::CategoricalArray{String},
        vnames::Vector{String}
    )
        new(nobs, nfeats, classnames, vnames)
    end
end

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
mutable struct BufferState{T<:Float,S<:Label}
    nc::Vector{S}
    ncl::Vector{S}
    ncr::Vector{S}
    Xf::Vector{T}
    yf::Vector{S}
    wf::Vector{S}

    function BufferState(
        ::Matrix{T},
        ::Vector{S},
        nclasses::Int,
        nobs::Int
    ) where {T<:Float,S<:Unsigned}
        nc = Vector{S}(undef, nclasses)
        ncl = Vector{S}(undef, nclasses)
        ncr = Vector{S}(undef, nclasses)
        Xf = Vector{T}(undef, nobs)
        yf = Vector{S}(undef, nobs)
        wf = Vector{S}(undef, nobs)

        new{T,S}(nc, ncl, ncr, Xf, yf, wf)
    end
end
