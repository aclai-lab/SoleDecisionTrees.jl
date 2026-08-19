# ---------------------------------------------------------------------------- #
#                                   utils                                      #
# ---------------------------------------------------------------------------- #
function assign(
    ::Type{R},
    y::CategoricalArray{S}
) where {R,S}
    classnames = sort!(unique(y))
    dict = Dict{S,R}(v => i for (i, v) in enumerate(classnames))
    return classnames, map(t -> dict[t], y)
end

function balance_weights(
    ::Matrix{T},
    y::AbstractVector{S}
) where {T,S}
    counts = countmap(y)
    allequal(values(counts)) && return ones(T, length(y))

    n = length(y)
    n_classes = length(counts)
    target = T(n / n_classes)
    weights_map = Dict{S,T}(c => target / k for (c, k) in counts)
    
    return T[weights_map[c] for c in y]
end

function check_data(
    ::Type{T},
    X::AbstractArray,
    y::AbstractVector{S},
    vnames::Vector
) where {T,S}
    X isa Matrix{T} || (X = Matrix{T}(X))
    nobs, nfeats = size(X)
    @assert length(y) == nobs "X and y dimension mismatch."
    @assert length(vnames) == nfeats "X and vnames dimension mismatch."
    check_missing(X, y)

    return X, nobs, nfeats
end

function check_missing(
    X::Matrix{T},
    y::AbstractVector{S}
) where {T,S}
    isinvalid(v) =
        ismissing(v) || isnothing(v) || (v isa AbstractFloat && isnan(v))

    any(isinvalid, X) &&
        throw(ArgumentError("X contains missing, nothing or NaN values."))
    any(isinvalid, y) &&
        throw(ArgumentError("y contains missing, nothing or NaN values."))
    return nothing
end

# ---------------------------------------------------------------------------- #
#                    buffer structures for decision trees                      #
# ---------------------------------------------------------------------------- #
struct TreeData{M,R,T}
    X::Matrix{T}
    y::Vector
    w::Vector{T}
    nobs::R
    nfeats::R
    vnames::Vector{String}
    classnames::Vector{String}

    function TreeData(
        ::DecisionTree{M,R,T},
        X::AbstractArray,
        y::AbstractVector{S};
        w::AbstractVector=balance_weights(X, y),
        vnames::Vector{String}=["V$i" for i in axes(X,2)]
    ) where {M<:Classifier,R,T,S}
        X, nobs, nfeats = check_data(T, X, y, vnames)
        classnames, y_coded = assign(R, y)
        new{M,R,T}(X, y_coded, w, R(nobs), R(nfeats), vnames, classnames)
    end

    function TreeData(
        ::DecisionTree{M,R,T},
        X::AbstractArray,
        y::AbstractVector;
        w::AbstractVector=ones(T, length(y)),
        vnames::Vector{String}=["V$i" for i in axes(X,2)]
    ) where {M<:Regressor,R,T}
        X, nobs, nfeats = check_data(T, X, y, vnames)
        new{M,R,T}(X, y, w, R(nobs), R(nfeats), vnames)
    end

    function TreeData(
        config::DecisionTree{M,R,T},
        Xdf::AbstractDataFrame,
        y;
        kwargs...
    ) where {M,R,T}
        TreeData(config, Matrix{T}(Xdf), y; vnames=names(Xdf), kwargs...)
    end
end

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
